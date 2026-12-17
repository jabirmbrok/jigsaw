"""Evaluate the saved Qwen3.5-4B QLoRA adapter on the shared eval5k test subset."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,torch
from transformers import AutoTokenizer,AutoModelForImageTextToText,BitsAndBytesConfig
from peft import PeftModel
from common import load,eval_rows,evaluate,log_result
MODEL='Qwen/Qwen3.5-4B'; ADAPTER=Path('results/qwen35_4b_qlora1/adapter')
SYS='You are a careful content moderator. A comment is toxic if it is rude, disrespectful, or unreasonable, and likely to make someone leave a discussion or give up on sharing their perspective. Answer only Yes or No.'
tok=AutoTokenizer.from_pretrained(ADAPTER); tok.padding_side='left'
yes,no=tok.encode('Yes',add_special_tokens=False),tok.encode('No',add_special_tokens=False)
df=eval_rows(load('test'))
texts=[tok.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':f'Comment: """{str(c)[:1800]}"""\nIs this comment toxic? Answer Yes or No.'}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for c in df.comment_text.fillna('')]
kw=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
m=AutoModelForImageTextToText.from_pretrained(MODEL,quantization_config=kw,device_map='cuda',dtype=torch.bfloat16,use_kernels=False)
m=PeftModel.from_pretrained(m,ADAPTER).eval(); scores=[]; t=time.time()
with torch.inference_mode():
 for st in range(0,len(texts),4):
  b=tok(texts[st:st+4],padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
  z=m(**b,logits_to_keep=1).logits[:,-1].float(); scores.extend((z[:,yes[0]]-z[:,no[0]]).cpu().numpy())
  if st and st%1000==0: print(f'{st}/{len(texts)} elapsed {time.time()-t:.0f}s',flush=True)
s=np.asarray(scores); rec={'run':'qwen35_4b_qlora_r16_qv_f0.01_eval5k','model':MODEL,'frac':.01,'n_train':18048,'epochs':1,'lr':1e-4,'max_len':256,'quant':'nf4','lora_r':16,'targets':'qv','dev_final':.88454,'eval_split':'shared_eval5k'}
rec.update(evaluate(df,s,'test_')); log_result('04_llm',rec,scores={'id':df.id.to_numpy(),'split':'test','score':s})
print({k:v for k,v in rec.items() if k.startswith('test_') or k in ('run','dev_final')},flush=True)
