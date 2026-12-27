# ONNX Compat Report

- Generated at: `2026-12-27T04:01:10Z`
- Command: `'bundle' 'exec' 'rake' 'test:all[cpu]'`
- Exit status: `0`
- Models: `130`
- Models with missing ops: `0`
- Unsupported op union size: `0`

## Test Summary

| Runs | Assertions | Failures | Errors | Skips |
| --- | --- | --- | --- | --- |
| 871 | 296079 | 0 | 0 | 0 |

## Per-Model Coverage

| Model | Status | Supported/Total | Coverage % | Missing Ops |
| --- | --- | --- | --- | --- |
| Klear | PASS | 377/377 | 100.0 |  |
| afm7 | PASS | 545/545 | 100.0 |  |
| afmoe | PASS | 362/362 | 100.0 |  |
| apertus | PASS | 340/340 | 100.0 |  |
| apertus1p5 | PASS | 369/369 | 100.0 |  |
| baichuan_m1 | PASS | 318/318 | 100.0 |  |
| bailing_hybrid | PASS | 407/407 | 100.0 |  |
| bailing_moe | PASS | 348/348 | 100.0 |  |
| bailing_moe_linear | PASS | 868/868 | 100.0 |  |
| bailing_moe_v3 | PASS | 447/447 | 100.0 |  |
| bitnet | PASS | 464/464 | 100.0 |  |
| cohere | PASS | 272/272 | 100.0 |  |
| cohere2 | PASS | 272/272 | 100.0 |  |
| dbrx | PASS | 385/385 | 100.0 |  |
| deepseek | PASS | 296/296 | 100.0 |  |
| deepseek_v2 | PASS | 402/402 | 100.0 |  |
| deepseek_v3 | PASS | 383/383 | 100.0 |  |
| deepseek_v32 | PASS | 383/383 | 100.0 |  |
| deepseek_v41 | PASS | 3607/3607 | 100.0 |  |
| dots1 | PASS | 376/376 | 100.0 |  |
| ernie4_5 | PASS | 278/278 | 100.0 |  |
| ernie4_5_moe | PASS | 343/343 | 100.0 |  |
| exaone | PASS | 266/266 | 100.0 |  |
| exaone4 | PASS | 304/304 | 100.0 |  |
| exaone_moe | PASS | 314/314 | 100.0 |  |
| falcon_h1 | PASS | 702/702 | 100.0 |  |
| flint | PASS | 314/314 | 100.0 |  |
| gear | PASS | 538/538 | 100.0 |  |
| gemma | PASS | 283/283 | 100.0 |  |
| gemma2 | PASS | 345/345 | 100.0 |  |
| gemma3 | PASS | 388/388 | 100.0 |  |
| gemma3_text | PASS | 388/388 | 100.0 |  |
| gemma3n | PASS | 1398/1398 | 100.0 |  |
| gemma4 | PASS | 551/551 | 100.0 |  |
| gemma4_text | PASS | 860/860 | 100.0 |  |
| glm | PASS | 274/274 | 100.0 |  |
| glm4 | PASS | 318/318 | 100.0 |  |
| glm4_moe | PASS | 379/379 | 100.0 |  |
| glm4_moe_lite | PASS | 376/376 | 100.0 |  |
| glm_moe_dsa | PASS | 377/377 | 100.0 |  |
| gpt2 | PASS | 228/228 | 100.0 |  |
| gpt_bigcode | PASS | 210/210 | 100.0 |  |
| gpt_neox | PASS | 295/295 | 100.0 |  |
| gpt_oss | PASS | 366/366 | 100.0 |  |
| gptj | PASS | 314/314 | 100.0 |  |
| granite | PASS | 301/301 | 100.0 |  |
| granitemoe | PASS | 331/331 | 100.0 |  |
| granitemoehybrid | PASS | 350/350 | 100.0 |  |
| helium | PASS | 278/278 | 100.0 |  |
| hunyuan | PASS | 294/294 | 100.0 |  |
| hunyuan_v1_dense | PASS | 300/300 | 100.0 |  |
| internlm2 | PASS | 290/290 | 100.0 |  |
| internlm3 | PASS | 304/304 | 100.0 |  |
| iquestloopcoder | PASS | 577/577 | 100.0 |  |
| jamba | PASS | 357/357 | 100.0 |  |
| kimi_k25 | PASS | 383/383 | 100.0 |  |
| kimi_k3 | PASS | 941/941 | 100.0 |  |
| kimi_linear | PASS | 379/379 | 100.0 |  |
| kimi_vl | PASS | 383/383 | 100.0 |  |
| laguna | PASS | 387/387 | 100.0 |  |
| lfm2 | PASS | 226/226 | 100.0 |  |
| lfm2-vl | PASS | 226/226 | 100.0 |  |
| lfm2_moe | PASS | 253/253 | 100.0 |  |
| lfm3 | PASS | 444/444 | 100.0 |  |
| lille-130m | PASS | 280/280 | 100.0 |  |
| llama | PASS | 266/266 | 100.0 |  |
| llama4 | PASS | 615/615 | 100.0 |  |
| llama4_text | PASS | 270/270 | 100.0 |  |
| longcat_flash | PASS | 742/742 | 100.0 |  |
| longcat_flash_ngram | PASS | 814/814 | 100.0 |  |
| mamba | PASS | 197/197 | 100.0 |  |
| mamba2 | PASS | 213/213 | 100.0 |  |
| mellum | PASS | 361/361 | 100.0 |  |
| mimo | PASS | 272/272 | 100.0 |  |
| mimo_v2_flash | PASS | 343/343 | 100.0 |  |
| minicpm | PASS | 275/275 | 100.0 |  |
| minicpm3 | PASS | 346/346 | 100.0 |  |
| minimax | PASS | 370/370 | 100.0 |  |
| minimax_m3_vl | PASS | 394/394 | 100.0 |  |
| ministral3 | PASS | 294/294 | 100.0 |  |
| mistral3 | PASS | 403/403 | 100.0 |  |
| mistral4 | PASS | 403/403 | 100.0 |  |
| mixtral | PASS | 316/316 | 100.0 |  |
| muse_glimmer | PASS | 338/338 | 100.0 |  |
| muse_spark | PASS | 465/465 | 100.0 |  |
| nanbeige | PASS | 522/522 | 100.0 |  |
| nanochat | PASS | 288/288 | 100.0 |  |
| nemotron | PASS | 299/299 | 100.0 |  |
| nemotron-nas | PASS | 165/165 | 100.0 |  |
| nemotron_h | PASS | 287/287 | 100.0 |  |
| olmo | PASS | 262/262 | 100.0 |  |
| olmo2 | PASS | 315/315 | 100.0 |  |
| olmo3 | PASS | 606/606 | 100.0 |  |
| olmo_hybrid | PASS | 390/390 | 100.0 |  |
| olmoe | PASS | 362/362 | 100.0 |  |
| openelm | PASS | 296/296 | 100.0 |  |
| phi | PASS | 304/304 | 100.0 |  |
| phi3 | PASS | 252/252 | 100.0 |  |
| phi3small | PASS | 332/332 | 100.0 |  |
| phimoe | PASS | 396/396 | 100.0 |  |
| phixtral | PASS | 334/334 | 100.0 |  |
| pixtral | PASS | 278/278 | 100.0 |  |
| plamo | PASS | 258/258 | 100.0 |  |
| plamo2 | PASS | 520/520 | 100.0 |  |
| plamo3 | PASS | 358/358 | 100.0 |  |
| prism_hadamard_qwen35 | PASS | 467/467 | 100.0 |  |
| qwen | PASS | 258/258 | 100.0 |  |
| qwen2 | PASS | 272/272 | 100.0 |  |
| qwen2_moe | PASS | 356/356 | 100.0 |  |
| qwen2_vl | PASS | 284/284 | 100.0 |  |
| qwen3 | PASS | 304/304 | 100.0 |  |
| qwen3_5 | PASS | 573/573 | 100.0 |  |
| qwen3_5_moe | PASS | 692/692 | 100.0 |  |
| qwen3_moe | PASS | 339/339 | 100.0 |  |
| qwen3_next | PASS | 659/659 | 100.0 |  |
| qwen3_vl | PASS | 318/318 | 100.0 |  |
| qwen3_vl_moe | PASS | 339/339 | 100.0 |  |
| qwen4_exp | PASS | 718/718 | 100.0 |  |
| recurrent_gemma | PASS | 431/431 | 100.0 |  |
| rwkv7 | PASS | 464/464 | 100.0 |  |
| seed_oss | PASS | 266/266 | 100.0 |  |
| smollm3 | PASS | 266/266 | 100.0 |  |
| solar_open | PASS | 304/304 | 100.0 |  |
| spark2_5 | PASS | 304/304 | 100.0 |  |
| stablelm | PASS | 300/300 | 100.0 |  |
| starcoder2 | PASS | 309/309 | 100.0 |  |
| step3p5 | PASS | 389/389 | 100.0 |  |
| talkie | PASS | 313/313 | 100.0 |  |
| telechat3 | PASS | 266/266 | 100.0 |  |
| youtu_llm | PASS | 342/342 | 100.0 |  |

## Unsupported Ops Union

none

## Unsupported Node Invocations

none
