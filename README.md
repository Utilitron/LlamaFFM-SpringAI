# LlamaFFM-SpringAI
LlamaFFM SpringAI Adapter

## Requirements
- JDK 22 or later
- Spring AI 1.1.x (built against 1.1.8)
- [LlamaFFM 1.1.0](https://github.com/Utilitron/LlamaFFM), pointed to your llama.cpp library. Its README says which builds work.

## Maven dependency
```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI</artifactId>
    <version>1.2.0</version>
</dependency>
```

It brings in LlamaFFM. To build this repository yourself, run `mvn install`.

## Spring Boot starter
For Spring Boot, take the starter instead. It brings in the adapter too:

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI-Starter</artifactId>
    <version>1.2.0</version>
</dependency>
```

```properties
spring.ai.llamaffm.chat.model-path=/path/to/model.gguf
spring.ai.llamaffm.chat.max-tokens=500
```

Then inject Spring AI's `ChatClient.Builder`, or `LlamaFFMChatModel` itself:

```java
@RestController
class ChatController {

    private final ChatClient chat;

    ChatController(ChatClient.Builder builder) {
        this.chat = builder.build();
    }

    @GetMapping("/ask")
    String ask(@RequestParam String question) {
        return chat.prompt(question).call().content();
    }
}
```

For embeddings, set `spring.ai.llamaffm.embedding.model-path` and inject `EmbeddingModel`. The model is loaded when the app starts and freed when it stops.

| Properties | For |
|------------|-----|
| `model-path`, `context-size`, `batch-size`, `gpu-layers`, `threads`, `flash-attention`, `pool-size` | Loading, under `spring.ai.llamaffm.chat` and `spring.ai.llamaffm.embedding` |
| `cpu-moe`, `cpu-moe-layers`, `moe-cache-mib`, `moe-cache-cpu-share` | Loading Mixture of Experts models that do not fit on the GPU, in the same places |
| `temperature`, `top-p`, `top-k`, `min-p`, `greedy`, `seed`, `max-tokens`, `stop-sequences`, `thinking` | Replies, under `spring.ai.llamaffm.chat` |
| `dimensions`, `truncate` | Embeddings, under `spring.ai.llamaffm.embedding` |

`pool-size` is the number of requests that can run at once, 4 by default. Each one takes memory for its own context.

If the app has starters for several providers, choose this one with `spring.ai.model.chat=llamaffm` and `spring.ai.model.embedding=llamaffm`. To configure a model in another way, declare your own `LlamaFFMChatModel` or `LlamaFFMEmbeddingModel` bean, which replaces the automatic one.

## Thinking

Turn the thinking of models such as Qwen on or off with `spring.ai.llamaffm.chat.thinking`, or for one prompt:

```java
var options = LlamaFFMChatOptions.builder().thinking(true).build();
ChatResponse response = chatModel.call(new Prompt("What is 17 * 23?", options));
response.getResult().getOutput().getText();                               // the answer
response.getResult().getOutput().getMetadata().get("reasoningContent");   // the thoughts
```

When streaming, each `ChatResponse` has the new thoughts, and the last one has all of them.

With `thinking` set, LlamaFFM uses the chat template in the model file, also for tools. Without it, nothing changes: the model decides whether to think, and its thoughts stay in the answer.

For models such as Qwen and gpt-oss, `thinking` needs a LlamaFFM version after 1.1.0. Version 1.1.0 leaves their thoughts and tool calls in the text.

## Large Mixture of Experts models

To run a model such as Qwen4 35B-A3B on a GPU that is too small for it, keep its experts in RAM:

```properties
spring.ai.llamaffm.chat.gpu-layers=99
spring.ai.llamaffm.chat.cpu-moe=true
spring.ai.llamaffm.chat.moe-cache-mib=4096
spring.ai.llamaffm.chat.pool-size=1
```

`moe-cache-mib` keeps the most used experts on the GPU as well. It is experimental, and each of the `pool-size` contexts has its own cache. The [LlamaFFM README](https://github.com/Utilitron/LlamaFFM) has the details. Without the starter, set these on `ModelConfig`.

## Finish reasons and token usage

From 1.2.0 on, a `ChatResponse` says why the reply ended and how many tokens it took:

```java
ChatResponse response = chatModel.call(new Prompt("Why is the sky blue?"));
response.getResult().getMetadata().getFinishReason(); // STOP, LENGTH or TOOL_CALLS
response.getMetadata().getUsage().getTotalTokens();
```

When streaming, the last `ChatResponse` has them. `LENGTH` means that the reply reached `maxTokens` or filled the context.

With tools, the usage covers all of the model's replies.

## Streaming with tools
From 1.2.0 on, `stream` runs tools like `call` does. The answer is streamed, but text that could be the start of a tool call, such as JSON or a code block, arrives in one piece at the end. To run tools yourself, turn `internalToolExecutionEnabled` off, and both methods return the model's tool calls.
