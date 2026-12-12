# HumDial Task 3 筛选版 v1

基于 [ASLP-lab/HumDial-EIBench](https://huggingface.co/datasets/ASLP-lab/HumDial-EIBench) 的 `no_concat` Task 3 数据制作。筛选时使用的上游修订号为 `0ed5b1b3881ce3d74d55798e89998cca514f79ad`。原始采集和标注归上游项目，引用请参见 [HumDial-EIBench 论文](https://arxiv.org/abs/2604.11594)。

| 语言 | 原始场次 | 保留场次 | 保留正文 WAV |
| --- | ---: | ---: | ---: |
| 中文 | 150 | 141 | 417 |
| 英文 | 150 | 143 | 431 |
| 合计 | 300 | 284 | 848 |

所有 1,200 条源音频均在本地转录，对照各轮标注筛查错位和边界内容缺失。排除了有问题或存疑的 16 场对话，并从保留场次剔除了最后的提问。保留的 WAV 与各自的源文件逐个校验了 SHA-256。

`no_concat/zh/task3.jsonl` 和 `no_concat/en/task3.jsonl` 分别索引两种语言，各轮的 `split_audio_file` 相对于对应索引所在目录。每场保留两个至四个连续正文轮次，`terminal_question_removed` 表示末轮提问已经从该清单移除。

从仓库根目录生成评测抽样清单。采集和分组评审见 [运行说明](../../session/README.md#humdial-task-3-分组评审)。

```powershell
python -m pip install -r session/requirements.txt
python session/run_humdial_task3.py --output-dir session/outputs/humdial_task3_screened_v1_run
```
