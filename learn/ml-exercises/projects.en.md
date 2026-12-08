# Hands-on ML projects

**English** · [中文](projects.md)

Why does a short request wait behind a long document? If you replace an indexed document, can a search still return the old version? Pick a question and try it locally. None of these six experiments needs a GPU or an API key.

## Choose a project {#projects}

| Experiment | Argument | What to check |
| --- | --- | --- |
| Data and evaluation | `data` | Which samples are quarantined? Does the overall score tell the same story as the slices? |
| Retrieval index | `retrieval` | After a revision or an access change, does SQLite still return the obsolete result? |
| Training recovery | `training` | Compare the next batch and parameter update after a restart with an uninterrupted run. |
| [Scheduling and latency](../../15-ai-infrastructure-and-distributed-systems/serving-bench.en.md#run) | `serving` | How many rounds does the short request wait under serial processing versus chunked prefill? |
| Receipt validation | `receipt` | If the amount disagrees with the evidence, is it accepted or sent for review? Extraction is simulated; there is no OCR model. |
| Review workflow | `review` | What happens to duplicate jobs, retries and jobs that exceed the budget? No model calls are involved. |

## Run one locally {#start}

[Download the lab files](../assets/model-labs.zip), unzip them, and open a terminal in that folder. Use Python 3.10 or later. The retrieval experiment also needs SQLite with FTS5.

```bash
python3 run_lab.py serving --output run-01
```

Replace `serving` with another argument from the table to switch experiments. Use a fresh output directory for each run so you can compare the results.

## Connect two experiments {#routes}

For a retrieval service, use `retrieval` to check which revision came back, then `serving` to see where a request waited. For training, inspect the sample mix in `data` and then the first update after a restart in `training`. Each experiment has its own fixture; one run's output isn't the next run's input.

## Look past the average {#depth}

Save the baseline and change one condition. For instance, if you cancel the long request, must the next short request get its first token sooner? Find the first scheduling decision that changed in the two traces before you compare the timings.

## Keep the evidence {#artifacts}

`input.json` records what went in and `report.json` records the outcome. The scheduling experiment also writes two traces, one entry per round. Keep the input, command and output together. A successful exit means the script finished, not that a model is ready for release.

## Return to the notes {#reading}

Compare the simulator with the [inference engines](../../06-systems/inference-frameworks.en.md) to see what it leaves out, or follow the [complete ML system](../../14-production-ml-and-recs/ml-system/README.en.md) from data to users.
