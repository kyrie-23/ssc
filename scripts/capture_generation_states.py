#!/usr/bin/env python3
"""Generate answers, then extract final-prompt states from identical saved inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compute_empirical_means import digest, load_records


@torch.inference_mode()
def generate_and_capture(model, tokenizer, prompt, out_dir, *, max_new_tokens=32,
                         max_input_tokens=4096, context='s_minus', example_id='',
                         chat=True, storage_dtype='float32', capture_mode='readout'):
    """Batch size one, ordinary cached greedy generation; fail on overlength.

    Default: generation without state retention, then a separate prompt forward
    saving only the last prompt position. all_tokens is an explicit legacy opt-in.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f'Output already exists: {out_dir}')
    if max_new_tokens < 1 or max_input_tokens < 1:
        raise ValueError('Token limits must be positive')
    if storage_dtype not in ('float32', 'float16'):
        raise ValueError('Unsupported storage dtype')
    if capture_mode not in ('readout', 'all_tokens'):
        raise ValueError('Unsupported capture mode')
    if chat:
        if not getattr(tokenizer, 'chat_template', None):
            raise ValueError('No chat template; explicitly select raw format for this tokenizer')
        formatted = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        # Template already includes its special tokens; do not add them twice.
        inputs = tokenizer(formatted, add_special_tokens=False, return_tensors='pt')
    else:
        formatted = prompt
        inputs = tokenizer(prompt, add_special_tokens=True, return_tensors='pt')
    length = inputs['input_ids'].shape[1]
    if not length or length > max_input_tokens:
        raise ValueError(f'Prompt has {length} tokens; allowed range 1..{max_input_tokens}; no truncation performed')
    context_limit = getattr(model.config, 'max_position_embeddings', None)
    if context_limit and length + max_new_tokens > context_limit:
        raise ValueError('Prompt plus generation budget exceeds model context limit')
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    out_dir.mkdir(parents=True)
    manifest = dict(status='RUNNING', id=str(example_id), context=context,
                    prompt=prompt, formatted_prompt=formatted, chat=chat,
                    input_ids=inputs['input_ids'][0].tolist(),
                    attention_mask=inputs['attention_mask'][0].tolist(),
                    max_new_tokens=max_new_tokens, storage_dtype=storage_dtype,
                    capture_mode=capture_mode,
                    generation='greedy, num_beams=1, use_cache=True', passes=[],
                    state_layout=('prompt_readout: [example=1, state index, hidden dimension]' if capture_mode == 'readout'
                                  else 'Each layer_N array: [batch=1, computed token positions, hidden dimension]'),
                    layer_convention='Model output_hidden_states order; embedding-stage entry first; final entry may include final normalization',
                    note=('Only final prompt position saved, using a separate forward of the exact generation inputs'
                          if capture_mode == 'readout' else 'Last emitted token has no state unless subsequently processed'))

    def write_manifest():
        temporary = out_dir/'manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(out_dir/'manifest.json')

    write_manifest()
    readout = []
    cursor = 0

    def before_forward(_module, args, kwargs):
        kwargs = dict(kwargs)
        kwargs['output_hidden_states'] = True
        return args, kwargs

    def after_forward(_module, args, kwargs, output):
        nonlocal cursor
        token_ids = kwargs.get('input_ids', args[0] if args else None)
        states = getattr(output, 'hidden_states', None)
        if token_ids is None or states is None:
            raise RuntimeError('Forward did not expose input_ids and hidden_states')
        n = token_ids.shape[1]
        if any(h.shape[:2] != (1, n) for h in states):
            raise RuntimeError('Unsupported forward layout; expected batch-one token-aligned states')
        index = len(manifest['passes'])
        arrays = dict(input_ids=token_ids.detach().cpu().numpy(),
                      sequence_positions=np.arange(cursor, cursor+n))
        dtype = torch.float32 if storage_dtype == 'float32' else torch.float16
        for layer, hidden in enumerate(states):
            arrays[f'layer_{layer:03d}'] = hidden.detach().to(device='cpu', dtype=dtype).numpy()
            if index == 0:
                readout.append(arrays[f'layer_{layer:03d}'][0, -1].astype(np.float32))
        filename = f'forward_{index:05d}.npz'
        np.savez_compressed(out_dir/filename, **arrays)
        manifest['passes'].append(dict(file=filename, phase='prefill' if index == 0 else 'decode',
                                       n_tokens=n, sequence_start=cursor, n_states=len(states),
                                       source_dtypes=[str(h.dtype) for h in states]))
        cursor += n
        write_manifest()

    was_training = model.training
    model.eval()
    pre = model.register_forward_pre_hook(before_forward, with_kwargs=True) if capture_mode == 'all_tokens' else None
    post = model.register_forward_hook(after_forward, with_kwargs=True) if capture_mode == 'all_tokens' else None
    try:
        # Do not ask generate to accumulate states: hooks stream them per forward.
        generated = model.generate(**inputs, do_sample=False, num_beams=1,
                                   num_return_sequences=1, use_cache=True,
                                   max_new_tokens=max_new_tokens,
                                   return_dict_in_generate=False, output_hidden_states=False,
                                   output_attentions=False, output_scores=False)
        emitted = generated[0, length:].tolist()
        manifest.update(status='GENERATED', generated_token_ids=emitted,
                        response=tokenizer.decode(emitted, skip_special_tokens=True),
                        response_with_special_tokens=tokenizer.decode(emitted, skip_special_tokens=False))
        write_manifest()
        if capture_mode == 'readout':
            # Reconstruct from saved IDs/mask, never from prompt text or a second
            # tokenizer call. Preserve any tokenizer-provided extra model inputs.
            extraction_inputs = dict(inputs)
            extraction_inputs['input_ids'] = torch.tensor([manifest['input_ids']], dtype=torch.long, device=device)
            extraction_inputs['attention_mask'] = torch.tensor([manifest['attention_mask']], dtype=torch.long, device=device)
            output = model(**extraction_inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            if not output.hidden_states:
                raise RuntimeError('No hidden states returned by extraction forward')
            dtype = torch.float32 if storage_dtype == 'float32' else torch.float16
            readout = [h[0, length-1].detach().to(device='cpu', dtype=dtype).numpy()
                       for h in output.hidden_states]
            manifest['extraction'] = dict(input_identical=True, position=length-1,
                                          n_states=len(readout), use_cache=False,
                                          source_dtypes=[str(h.dtype) for h in output.hidden_states])
            del output
        else:
            if not manifest['passes'] or manifest['passes'][0]['n_tokens'] != length:
                raise RuntimeError('Missing full-prompt prefill capture')
            if cursor != length + max(0, len(emitted)-1):
                raise RuntimeError('Unexpected generation/cache layout')
        np.savez_compressed(out_dir/'prompt_readout.npz', ids=np.array([str(example_id)]),
                            **{'H_'+context: np.stack(readout)[None]})
        manifest['status'] = 'COMPLETE'
        write_manifest()
    except Exception as exc:
        manifest.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        write_manifest()
        raise
    finally:
        if pre is not None:
            pre.remove()
        if post is not None:
            post.remove()
        model.train(was_training)
    return manifest


def resume_manifest(folder, record, context, args):
    """Reuse only complete captures with matching inputs and capture settings."""
    manifest=json.loads((folder/'manifest.json').read_text())
    expected=dict(status='COMPLETE',id=str(record['id']),context=context,
        prompt=record[context]['prompt'],chat=args.format=='chat',max_new_tokens=args.max_new_tokens,
        capture_mode=args.capture_mode,storage_dtype=args.storage_dtype)
    for key,value in expected.items():
        if manifest.get(key)!=value:raise ValueError(f'Cannot resume {folder}: mismatched/incomplete {key}')
    with np.load(folder/'prompt_readout.npz',allow_pickle=False) as z:
        h=z['H_'+context]
        if z['ids'].tolist()!=[str(record['id'])] or h.ndim!=3 or h.shape[0]!=1 or not np.isfinite(h).all():
            raise ValueError(f'Invalid saved readout: {folder}')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts', type=Path, required=True, help='Frozen JSONL: id, gold_a, gold_b, s_minus/s_plus/s_null each containing prompt')
    p.add_argument('--out_dir', type=Path, required=True)
    p.add_argument('--model_name', required=True)
    p.add_argument('--revision', help='Pinned model/tokenizer revision')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--torch_dtype', choices=('float32','float16','bfloat16'), default='bfloat16')
    p.add_argument('--storage_dtype', choices=('float32','float16'), default='float32')
    p.add_argument('--capture_mode', choices=('readout','all_tokens'), default='readout',
                   help='readout: two passes, final prompt position only; all_tokens: large legacy archive')
    p.add_argument('--contexts', nargs='+', choices=('s_minus','s_plus','s_null'), default=['s_minus','s_plus','s_null'])
    p.add_argument('--max_new_tokens', type=int, default=32)
    p.add_argument('--max_input_tokens', type=int, default=4096)
    p.add_argument('--format', choices=('chat','raw'), default='chat')
    p.add_argument('--resume',action='store_true',help='Reuse complete per-context captures; permit increasing max_input_tokens')
    args = p.parse_args()
    previous=None
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if args.out_dir.exists():
        if not args.resume:p.error('Choose a new output directory or use --resume')
        previous=json.loads((args.out_dir/'run.json').read_text())
        if previous['inputs_sha256']!=digest(args.prompts):raise ValueError('Frozen prompts changed since capture')
        for key in config:
            if key in ('resume','device','prompts','out_dir','max_input_tokens'):continue
            if previous['args'].get(key)!=config[key]:raise ValueError(f'Resume configuration differs: {key}')
        if args.max_input_tokens<previous['args']['max_input_tokens']:raise ValueError('Resume cannot lower the prompt limit')
    elif args.resume:p.error('--resume requires an existing run directory')
    records = load_records(args.prompts)
    if not records:
        p.error('No frozen prompts found')
    for record in records.values():
        for key in ('gold_a','gold_b'):
            if not isinstance(record.get(key), str) or not record[key].strip():
                p.error(f'Missing {key} for {record["id"]}')
        for context in args.contexts:
            if not isinstance(record.get(context, {}).get('prompt'), str) or not record[context]['prompt'].strip():
                p.error(f'Missing {context} prompt for {record["id"]}')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)
    # Check lengths before loading model weights so another long prompt cannot
    # waste a partially completed GPU run. Never truncate or rebuild prompts.
    for i,record in enumerate(records.values()):
        for context in args.contexts:
            folder=args.out_dir/f'example_{i:06d}'/context
            if previous and folder.exists():continue
            text=record[context]['prompt']
            if args.format=='chat':
                text=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
            length=tokenizer(text,add_special_tokens=args.format=='raw',return_tensors='pt')['input_ids'].shape[1]
            if not 0<length<=args.max_input_tokens:
                raise ValueError(f'Preflight: {record["id"]}/{context} has {length} tokens; limit {args.max_input_tokens}. No model loaded.')
    model = AutoModelForCausalLM.from_pretrained(args.model_name, revision=args.revision,
                                                torch_dtype=getattr(torch,args.torch_dtype)).to(args.device)
    if previous and previous.get('model_commit')!=getattr(model.config,'_commit_hash',None):
        raise ValueError('Resume checkpoint revision differs')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    args.out_dir.mkdir(parents=True,exist_ok=bool(previous))
    run = dict(status='RUNNING', args=config,
               inputs_sha256=digest(args.prompts), script_sha256=digest(Path(__file__)),
               model_commit=getattr(model.config,'_commit_hash',None),
               torch_version=torch.__version__, completed_contexts=0)
    if previous:
        run['resume_history']=previous.get('resume_history',[])+[dict(
            status=previous['status'],completed_contexts=previous['completed_contexts'],
            max_input_tokens=previous['args']['max_input_tokens'],script_sha256=previous['script_sha256'])]
    (args.out_dir/'run.json').write_text(json.dumps(run, indent=2)+'\n')
    try:
        response_path=args.out_dir/'responses.resume.jsonl' if previous else args.out_dir/'responses.jsonl'
        with response_path.open('w') as stream:
            for i, (sid, record) in enumerate(records.items()):
                response = dict(id=sid, gold_a=record['gold_a'], gold_b=record['gold_b'])
                for context in args.contexts:
                    folder=args.out_dir/f'example_{i:06d}'/context
                    if previous and folder.exists():
                        result=resume_manifest(folder,record,context,args)
                    else:
                        print(f'Capturing {i+1}/{len(records)} {sid}/{context}',flush=True)
                        result = generate_and_capture(model, tokenizer, record[context]['prompt'],
                            folder, max_new_tokens=args.max_new_tokens,
                            max_input_tokens=args.max_input_tokens, context=context, example_id=sid,
                            chat=args.format == 'chat', storage_dtype=args.storage_dtype,
                            capture_mode=args.capture_mode)
                    key = {'s_minus':'m','s_plus':'p','s_null':'s0'}[context]
                    response[key+'_response'] = result['response']
                    response[key+'_token_ids'] = result['generated_token_ids']
                    run['completed_contexts'] += 1
                stream.write(json.dumps(response)+'\n'); stream.flush()
        if previous:response_path.replace(args.out_dir/'responses.jsonl')
        run['status'] = 'COMPLETE'
    except Exception as exc:
        run.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (args.out_dir/'run.json').write_text(json.dumps(run, indent=2)+'\n')


if __name__ == '__main__':
    main()
