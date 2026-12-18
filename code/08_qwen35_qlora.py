"""QLoRA Qwen3.5-4B on the nested 1% Jigsaw training split."""
import sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from common import load, subset, evaluate, log_result, eval_rows

MODEL='Qwen/Qwen3.5-4B'
SYS='You are a careful content moderator. A comment is toxic if it is rude, disrespectful, or unreasonable, and likely to make someone leave a discussion or give up on sharing their perspective. Answer only Yes or No.'

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--frac',type=float,default=.01); ap.add_argument('--epochs',type=int,default=1)
 ap.add_argument('--bs',type=int,default=2); ap.add_argument('--accum',type=int,default=8)
 ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--max_len',type=int,default=256)
 ap.add_argument('--seed',type=int,default=0); a=ap.parse_args()
 torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.set_per_process_memory_fraction(.95)
 tok=AutoTokenizer.from_pretrained(MODEL); tok.padding_side='left'
 yes,no=tok.encode('Yes',add_special_tokens=False),tok.encode('No',add_special_tokens=False)
 assert len(yes)==len(no)==1,(yes,no)
 bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
 m=AutoModelForImageTextToText.from_pretrained(MODEL,quantization_config=bnb,device_map='cuda',dtype=torch.bfloat16,use_kernels=False)
 m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
 cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
 m=get_peft_model(m,cfg); m.config.use_cache=False; m.print_trainable_parameters()
 def prompt(c):
  return tok.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':f'Comment: """{str(c)[:1800]}"""\\nIs this comment toxic? Answer Yes or No.'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 tr=load('train',['comment_text']); tr=subset(tr,a.frac)
 dev=eval_rows(load('dev')); test=eval_rows(load('test'))
 def enc(df):
  return tok([prompt(c) for c in df.comment_text.fillna('')],truncation=True,max_length=a.max_len,add_special_tokens=False)
 et,ed,ev=enc(tr),enc(dev),enc(test)
 dev_y=dev.y.to_numpy(); test_y=test.y.to_numpy()
 opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr)
 N=len(tr); steps=(N+a.bs*a.accum-1)//(a.bs*a.accum)
 best=-1; out=Path(f'results/qwen35_4b_qlora_f{a.frac:g}_s{a.seed}'); out.mkdir(parents=True,exist_ok=True)
 def predict(data):
  m.eval(); ss=[]
  with torch.inference_mode():
   for st in range(0,len(data['input_ids']),a.bs):
    batch=tok.pad({k:data[k][st:st+a.bs] for k in ('input_ids','attention_mask')},padding=True,return_tensors='pt').to('cuda')
    logits=m(**batch,logits_to_keep=1).logits[:,-1].float()
    ss.extend((logits[:,yes[0]]-logits[:,no[0]]).cpu().numpy())
  return np.asarray(ss)
 t0=time.time()
 for ep in range(a.epochs):
  m.train(); order=np.random.permutation(N); opt.zero_grad(set_to_none=True); running=0
  for j,st in enumerate(range(0,N,a.bs)):
   ix=order[st:st+a.bs]; batch=tok.pad({k:[et[k][i] for i in ix] for k in ('input_ids','attention_mask')},padding=True,return_tensors='pt').to('cuda')
   z=m(**batch,logits_to_keep=1).logits[:,-1].float(); y=torch.tensor(tr.y.to_numpy()[ix],device='cuda',dtype=torch.float32)
   loss=torch.nn.functional.binary_cross_entropy_with_logits(z[:,yes[0]]-z[:,no[0]],y)/a.accum
   loss.backward(); running+=loss.item()*a.accum
   if (j+1)%a.accum==0 or st+a.bs>=N:
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.0); opt.step(); opt.zero_grad(set_to_none=True)
   if (j+1)%500==0: print(f'epoch {ep+1} batch {j+1}/{(N+a.bs-1)//a.bs} loss {running/(j+1):.4f} elapsed {time.time()-t0:.0f}s',flush=True)
  sd=predict(ed); met=evaluate(dev,sd,'dev_'); print('dev',met.get('dev_final'),flush=True)
  if met.get('dev_final',0)>best:
   best=met['dev_final']; m.save_pretrained(out/'adapter'); tok.save_pretrained(out/'adapter')
   np.save(out/'dev_scores.npy',sd)
 # evaluate selected final adapter on private test once
 st=predict(ev); rec={'run':f'qwen35_4b_qlora_r16_qv_f{a.frac:g}_s{a.seed}','model':MODEL,'frac':a.frac,'n_train':N,'eval_split':'shared_eval5k','epochs':a.epochs,'lr':a.lr,'max_len':a.max_len,'quant':'nf4','lora_r':16,'targets':'qv','train_secs':round(time.time()-t0,1)}
 rec.update(evaluate(test,st,'test_')); log_result('04_llm',rec,scores={'id':test.id.to_numpy(),'split':'test','score':st})
 print({k:v for k,v in rec.items() if k.startswith('test_') or k in ('run','train_secs')},flush=True)
if __name__=='__main__': main()
