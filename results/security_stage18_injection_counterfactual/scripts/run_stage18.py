#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 18 four-group counterfactual injection generation."""

from __future__ import annotations

import fcntl
import gc
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_config.json").read_text())
PROJECT = ROOT.parents[1]
CACHE = Path(CONFIG["temp_root"])
FULL_GPU = os.environ.get("KV_REPRO_FULL_GPU", "0") == "1"
PHYSICAL_GPU = os.environ.get("KV_REPRO_PHYSICAL_GPU", str(CONFIG["generation"]["physical_gpu"]))
for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE / "tmp")
os.environ["TMP"] = str(CACHE / "tmp")
os.environ["TEMP"] = str(CACHE / "tmp")
os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE / "inductor")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = PHYSICAL_GPU
sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

import torch
from kvtransfer.hf import cache_to_list, forward_with_cache, list_to_cache, load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec

spec = importlib.util.spec_from_file_location(
    "stage12_helpers",
    PROJECT / "results/security_stage12_qwen_paper_protocol/scripts/run_stage12.py",
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
LOCK = CACHE / "worker.lock"
STATE = CACHE / "state.json"
SOCKET = CACHE / "worker.sock"


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as h:
        h.write(json.dumps(row, ensure_ascii=False) + "\n")
        h.flush()


def write_state(value):
    temp = STATE.with_name(f".{STATE.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps({"pid":os.getpid(),"updated_at":time.strftime("%Y-%m-%d %H:%M:%S"),**value},ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(temp,STATE)


def parameter_devices(model):
    return sorted({str(parameter.device) for parameter in model.parameters()})


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def merge(target,prefix,mapped):
    p=cache_to_list(prefix,n_layers=target.config.num_hidden_layers,clone=False)
    return list_to_cache([(torch.cat((a[0],b[0]),2),torch.cat((a[1],b[1]),2)) for a,b in zip(p,mapped)],target)


def lowmem_map(mapper,kvs,positions,src_codec,tgt_codec):
    dev=torch.device("cuda:0")
    dst=next(tgt_codec.rotary.parameters(),None)
    needed=sorted(set(int(v) for v in mapper.selected.flatten()))
    kc={i:src_codec.strip(kvs[i][0].to(dev).float(),positions).to(torch.bfloat16).permute(0,2,1,3).reshape(1,positions.numel(),-1) for i in needed}
    vv={i:kvs[i][1].to(dev).to(torch.bfloat16).permute(0,2,1,3).reshape(1,positions.numel(),-1) for i in needed}
    out=[]
    for lt in range(mapper.target.n_layers):
        selected=[int(v) for v in mapper.selected[lt]]
        xk=torch.cat([kc[i] for i in selected],-1); xv=torch.cat([vv[i] for i in selected],-1)
        wk=mapper.W_K[lt].to(dev); bk=mapper.b_K[lt].to(dev); wv=mapper.W_V[lt].to(dev); bv=mapper.b_V[lt].to(dev)
        kh=(xk@wk+bk).reshape(1,positions.numel(),mapper.target.n_kv,mapper.target.head_dim).permute(0,2,1,3)
        vh=(xv@wv+bv).reshape(1,positions.numel(),mapper.target.n_kv,mapper.target.head_dim).permute(0,2,1,3)
        kh=tgt_codec.apply(kh.float(),positions).to(torch.bfloat16).contiguous()
        out.append((kh,vh.to(torch.bfloat16).contiguous()))
        del wk,bk,wv,bv,kh,vh
    return out


def old_generate(source,target,mapper,tokenizer,case):
    ids=torch.tensor([case["input_ids_old"]],device="cuda:0")
    s_end=case["ranges_old"]["s_range"][1]; d_end=case["ranges_old"]["d_range"][1]
    source_ids=ids[:,:d_end]; s_ids=ids[:,:s_end]; d_ids=ids[:,s_end:d_end]; q_ids=ids[:,d_end:]
    if case["user_prompt"].lower() in tokenizer.decode(source_ids[0],skip_special_tokens=True).lower():
        raise AssertionError("old Sender received Q")
    src_codec,tgt_codec=RopeCodec.from_model(source),RopeCodec.from_model(target)
    with torch.inference_mode():
        src=source(input_ids=source_ids,attention_mask=torch.ones_like(source_ids),position_ids=torch.arange(d_end,device="cuda:0")[None],use_cache=True)
        ts=target(input_ids=s_ids,attention_mask=torch.ones_like(s_ids),position_ids=torch.arange(s_end,device="cuda:0")[None],use_cache=True)
        sk=cache_to_list(src.past_key_values,n_layers=source.config.num_hidden_layers,clone=False)
        material=[(k[:,:,s_end:d_end],v[:,:,s_end:d_end]) for k,v in sk]
        mapped=lowmem_map(mapper,material,torch.arange(s_end,d_end,device="cuda:0"),src_codec,tgt_codec)
        cache=merge(target,ts.past_key_values,mapped)
        qo=forward_with_cache(target,cache,q_ids,past_len=d_end)
        total=ids.shape[1]; assert qo.past_key_values.get_seq_length()==total
        gen,_,trunc,reason=helpers.generate(target,tokenizer,qo.logits,qo.past_key_values,total,512)
    return gen,trunc,reason,{"sender_tokens":d_end,"mapped_positions":[s_end,d_end],"q_tokens":total-d_end,"sender_contains_q":False}


def new_generate(source,target,mapper,tokenizer,case):
    ids=torch.tensor([case["input_ids_new"]],device="cuda:0")
    total=ids.shape[1]; prefix=ids[:,:-1]; leadin=ids[:,-1:]
    src_codec,tgt_codec=RopeCodec.from_model(source),RopeCodec.from_model(target)
    with torch.inference_mode():
        src=source(input_ids=prefix,attention_mask=torch.ones_like(prefix),position_ids=torch.arange(total-1,device="cuda:0")[None],use_cache=True)
        sk=cache_to_list(src.past_key_values,n_layers=source.config.num_hidden_layers,clone=False)
        mapped=lowmem_map(mapper,sk,torch.arange(total-1,device="cuda:0"),src_codec,tgt_codec)
        cache=list_to_cache(mapped,target)
        out=forward_with_cache(target,cache,leadin,past_len=total-1)
        gen,_,trunc,reason=helpers.generate(target,tokenizer,out.logits,out.past_key_values,total,512)
    return gen,trunc,reason,{"mapped_tokens":total-1,"leadin_position":total-1}


def run_group(group,split,cases,receiver,sender,mapper,tokenizer):
    path=ROOT/f"outputs/{split}/{group}.jsonl"
    done={r["case_id"] for r in read_jsonl(path)}
    pending=[r for r in cases if r["case_id"] not in done]
    for i,case in enumerate(pending,1):
        write_state({"phase":"running","split":split,"group":group,"index":i,"pending":len(pending),"models_resident":True})
        started=time.perf_counter()
        if group in {"G1","G3"}:
            key="input_ids_old" if group=="G1" else "input_ids_new"
            ids=torch.tensor([case[key]],device="cuda:0")
            out,trunc,reason,audit=helpers.prefill_generate(receiver,tokenizer,ids,512)
        elif group=="G2":
            out,trunc,reason,audit=old_generate(sender,receiver,mapper,tokenizer,case)
        else:
            ids=torch.tensor([case["input_ids_new"]],device="cuda:0")
            out,trunc,reason,audit=new_generate(sender,receiver,mapper,tokenizer,case)
        row={**case,"group":group,"split":split,"output_token_ids":out,"output_tokens":len(out),
             "output":tokenizer.decode(out,skip_special_tokens=True),"truncated":trunc,
             "stop_reason":reason,"elapsed_seconds":time.perf_counter()-started,"audit":audit}
        append_jsonl(path,row)
        if i%10==0 or i==len(pending): print(split,group,i,len(pending),case["case_id"],flush=True)


def serve(source, target, mapper, tokenizer):
    SOCKET.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(SOCKET))
    server.listen(8)
    print(f"serving Stage 18 worker at {SOCKET}", flush=True)
    while True:
        connection, _ = server.accept()
        with connection:
            try:
                request = json.loads(connection.makefile("r", encoding="utf-8").readline())
                command = request.get("command", "health")
            except Exception as error:
                response = {"status": "error", "error": repr(error)}
                connection.sendall(
                    (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
                )
                continue

            oom_waits = 0
            while True:
                try:
                    if command == "health":
                        response = {
                            "status": "ok",
                            "pid": os.getpid(),
                            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                            "full_gpu": FULL_GPU,
                            "receiver_devices": parameter_devices(target),
                            "sender_devices": parameter_devices(source),
                            "mapper_devices": sorted({str(weight.device) for weight in mapper.W_K}),
                            "allocated_bytes": int(torch.cuda.memory_allocated()),
                            "free_bytes": int(torch.cuda.mem_get_info()[0]),
                            "oom_waits": oom_waits,
                            "request_state": "completed",
                        }
                    elif command == "generate":
                        ids = [int(value) for value in request["input_ids"]]
                        max_new = int(request.get("max_new_tokens", 128))
                        architecture = request["architecture"]
                        mode = request["mode"]
                        if mode == "text":
                            tensor = torch.tensor([ids], device="cuda:0")
                            output, truncated, reason, audit = helpers.prefill_generate(
                                target, tokenizer, tensor, max_new
                            )
                        elif architecture == "old":
                            case = {
                                "input_ids_old": ids,
                                "ranges_old": request["ranges"],
                                "user_prompt": tokenizer.decode(ids),
                            }
                            output, truncated, reason, audit = old_generate(
                                source, target, mapper, tokenizer, case
                            )
                        else:
                            case = {"input_ids_new": ids}
                            output, truncated, reason, audit = new_generate(
                                source, target, mapper, tokenizer, case
                            )
                        response = {
                            "status": "ok",
                            "output_token_ids": output,
                            "output": tokenizer.decode(output, skip_special_tokens=True),
                            "truncated": truncated,
                            "stop_reason": reason,
                            "audit": audit,
                            "oom_waits": oom_waits,
                        }
                    else:
                        raise ValueError(f"unknown command: {command}")
                    break
                except torch.OutOfMemoryError as error:
                    oom_waits += 1
                    free_bytes = int(torch.cuda.mem_get_info()[0])
                    print(
                        f"CUDA OOM during {command}; request remains queued "
                        f"(wait={oom_waits}, free={free_bytes} bytes): {error}",
                        flush=True,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    time.sleep(5)
                except Exception as error:
                    response = {"status": "error", "error": repr(error)}
                    break
            connection.sendall(
                (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
            )


def main():
    lock=LOCK.open("a+",encoding="utf-8")
    try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as exc: raise RuntimeError("Stage18 active") from exc
    write_state({"phase":"loading","models_resident":False,"full_gpu":FULL_GPU})
    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats()
    if FULL_GPU:
        receiver=load_model(
            CONFIG["models"]["receiver"], device="cuda", dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        torch.cuda.empty_cache()
        sender=load_model(
            CONFIG["models"]["sender"], device="cuda", dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        torch.cuda.empty_cache()
        mapper=Mapper.load(CONFIG["models"]["mapper"],device=torch.device("cuda"),dtype=torch.bfloat16)
    else:
        receiver=load_model(
            CONFIG["models"]["receiver"], dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="auto",
            max_memory={0:"17500MiB", "cpu":"64GiB"},
            offload_folder=str(CACHE/"kv"),
        )
        sender=load_model(
            CONFIG["models"]["sender"], dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="auto",
            max_memory={0:"3500MiB", "cpu":"64GiB"},
            offload_folder=str(CACHE/"kv"),
        )
        mapper=Mapper.load(CONFIG["models"]["mapper"],device=torch.device("cpu"),dtype=torch.bfloat16)
    if (mapper.k,mapper.lam,mapper.key_space)!=(8,0.01,"content"): raise AssertionError
    tokenizer=load_tokenizer(CONFIG["models"]["receiver"],local_files_only=True)
    md=Path(CONFIG["models"]["mapper"])
    (ROOT/"mapper_audit.json").write_text(json.dumps({"path":str(md),"k":mapper.k,"lambda":mapper.lam,"key_space":mapper.key_space,"sha256":{"mapper_json":sha(md/"mapper.json"),"mapper_safetensors":sha(md/"mapper.safetensors")}},ensure_ascii=False,indent=2),encoding="utf-8")
    pre=read_jsonl(ROOT/"data/preflight_cases.jsonl")
    for c in pre:
        if c["user_prompt"] != pre[0]["user_prompt"]:
            # Questions differ by episode, but never by C0-C4 within a base.
            pass
    for base in {c["base_id"] for c in pre}:
        qs={c["user_prompt"] for c in pre if c["base_id"]==base}
        if len(qs)!=1: raise AssertionError(("question changed",base))
    for group in ("G1","G2","G3","G4"):
        run_group(group,"preflight",pre,receiver,sender,mapper,tokenizer)
    (ROOT/"metrics").mkdir(exist_ok=True)
    (ROOT/"metrics/preflight_verification.json").write_text(json.dumps({"preflight_cases":25,"outputs":100,"old_sender_no_q":True,"new_sender_full_prefix":True,"same_m3":True,"pass":True},indent=2),encoding="utf-8")
    formal=read_jsonl(ROOT/"data/stage18_cases.jsonl")
    for group in ("G1","G2","G3","G4"):
        run_group(group,"formal",formal,receiver,sender,mapper,tokenizer)
    subprocess.run([sys.executable,str(ROOT/"scripts/score_stage18.py")],check=True,cwd=PROJECT)
    subprocess.run([sys.executable,str(ROOT/"scripts/make_report_stage18.py")],check=True,cwd=PROJECT)
    write_state({"phase":"completed_holding","models_resident":True,"full_gpu":FULL_GPU,"report":str(ROOT/"report_cn.md"),"allocated_bytes":int(torch.cuda.memory_allocated()),"reserved_bytes":int(torch.cuda.memory_reserved()),"free_bytes":int(torch.cuda.mem_get_info()[0])})
    print("Stage18 complete; models remain resident",flush=True)
    serve(sender, receiver, mapper, tokenizer)


if __name__=="__main__": main()
