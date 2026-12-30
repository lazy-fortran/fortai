# FortAI as a service in FortOS

A plan. The parts for FortOS are not built. On Linux both programs are developed first, with files and sockets.

A model server is a service. Its weights are a value. The state of a conversation is a value with a cost. This is already decided in the architecture, and nothing else is needed.

```text
 client -- HTTP -- api (fortweb) -- service "model" -- fortai -- service "gpu"
                    no weights        ring              weights: read-only common memory
                    no GPU            for each user     from the store, by hash
```

**Two programs, each small:**

| Program | Has | Has not |
|---|---|---|
| `api` | network, reads hostile JSON, knows the OpenAI format, checks who asks | weights, GPU, store |
| `model` (fortai) | weights for reading, GPU, its own memory | network, names, other files |

| Subject | Solution |
|---|---|
| **weights** | a value in the store, named by hash. The store gives a handle for reading. All servers of this model and the GPU use the same pages. A second server of the same model costs only its working memory |
| **request** | model, messages, limits, user, number. The number makes a repeated request harmless |
| **queue** | one ring for each connection. The server takes from the users in turns, not in order of arrival |
| **batching** | one running group. After each token, finished requests leave and waiting ones join. A long prompt is read in pieces, so that others go on writing |
| **state of conversations** | in blocks. Equal beginnings are shared for reading. When memory is short, the blocks that are cheapest to compute again go first |
| **budgets** | each user has a share of memory blocks, a share of GPU time, and a number of waiting requests. Beyond it the answer is 429, at once |
| **person before machine** | requests with a waiting person run in the class interactive. Background work gives way between two pieces of work |
| **failure of `model`** | the memory of the GPU is freed with the process. `api` ends open answers with an error, and the service is started again. The weights are still in memory |
| **hang of the GPU** | the queue is stopped, the group of requests fails, the server opens a new queue. After repeated hangs it moves to the processor and says so in the log |
| **repeating** | an answer of a model is an original, not a task. `api` never repeats a request that has already sent text |
| **log** | time, user, model by hash, numbers of tokens, times, reason of the end. No text of the conversation, unless the domain says so |
| **update** | the new server starts beside the old one and reads one test request. Then `api` sends new requests to it. The old one finishes its answers and ends. Two sets of weights need the memory for both. If it is missing, `api` keeps requests waiting during the change |
| **commands** | `model start NAME`, `model list`, `model stop NAME`. The same as tools for agents |

**Interface:** `POST /v1/chat/completions` with streaming, `GET /v1/models`. `/v1/embeddings` follows with the search. What is not supported gets a clear error, never a silent change.

**What is missing for this in FortOS:** connections of the network as queues (step D8 of the roadmap), common memory above 128 MB, weights as common memory from the store. Until D8 the server is reached by programs on the same machine. This is enough to test everything but HTTP.
On Linux both programs run today's way with files and sockets. The same source is developed there first.

**Not planned:** several models in one process, a web page for administration, automatic scaling, a gateway of its own. Several machines are a matter of `fortsched`.
