# LlamaFFM-SpringAI

**Use local GGUF models in Spring AI, running on llama.cpp inside your JVM. No separate server process.**

[![Release](https://img.shields.io/github/v/release/Utilitron/LlamaFFM-SpringAI)](https://github.com/Utilitron/LlamaFFM-SpringAI/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

LlamaFFM-SpringAI provides a Spring AI `ChatModel` and `EmbeddingModel` on top of [LlamaFFM](https://github.com/Utilitron/LlamaFFM), which calls llama.cpp from Java without JNI.

Add the Spring Boot starter, set `LLAMA_LIB_PATH` to your llama.cpp library, and choose a model file:

```properties
spring.ai.llamaffm.chat.model-path=/path/to/model.gguf
spring.ai.llamaffm.chat.max-tokens=500
```

Then use Spring AI as usual:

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

- **Chat**, all at once or streamed
- **Tool calling** through `ChatClient`, also while streaming
- **Embeddings** for vector stores and RAG

## Which Version Do I Need?

| Spring AI | LlamaFFM-SpringAI | Branch |
|-----------|-------------------|--------|
| 2.1.x (built against 2.1.1) | 2.2.0 | `main` |
| 1.1.x (built against 1.1.8) | 1.2.0 | `release/1.x` |

Both need JDK 22 or later.

## Installation

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI-Starter</artifactId>
    <version>2.2.0</version>
</dependency>
```

The starter brings in the adapter and LlamaFFM. To use only the adapter, without Spring Boot, take `LlamaFFM-SpringAI` instead.

Point LlamaFFM to your llama.cpp library before you start the app:

```bash
export LLAMA_LIB_PATH=/path/to/libllama.so
```

The [LlamaFFM README](https://github.com/Utilitron/LlamaFFM) explains how to get llama.cpp and which builds work.

Start your app with `--enable-native-access=ALL-UNNAMED` to avoid Java's warning about native code.

To build this repository yourself, run `mvn install`.

## Using the Starter

Set `model-path` as [above](#llamaffm-springai), then inject Spring AI's `ChatClient.Builder`, or `LlamaFFMChatModel` itself. Set `max-tokens` too. Without it, a model that never ends its reply keeps generating.

For embeddings, set `spring.ai.llamaffm.embedding.model-path` and inject `EmbeddingModel`. The model is loaded when the app starts and freed when it stops.

| Properties | For |
|------------|-----|
| `model-path`, `context-size`, `batch-size`, `gpu-layers`, `threads`, `flash-attention`, `pool-size` | Loading, under `spring.ai.llamaffm.chat` and `spring.ai.llamaffm.embedding` |
| `cpu-moe`, `cpu-moe-layers`, `moe-cache-mib`, `moe-cache-cpu-share` | Loading Mixture of Experts models that do not fit on the GPU, in the same places |
| `temperature`, `top-p`, `top-k`, `min-p`, `greedy`, `seed`, `max-tokens`, `stop-sequences`, `thinking` | Replies, under `spring.ai.llamaffm.chat` |
| `dimensions`, `truncate` | Embeddings, under `spring.ai.llamaffm.embedding` |

`pool-size` is the number of requests that can run at once, 4 by default. Each one takes memory for its own context.

If the app has starters for several providers, choose this one with `spring.ai.model.chat=llamaffm` and `spring.ai.model.embedding=llamaffm`. To configure a model in another way, declare your own `LlamaFFMChatModel` or `LlamaFFMEmbeddingModel` bean, which replaces the automatic one.

### Without the Starter

With only the adapter, create the models yourself:

```java
try (var llm = new LlmService()) {
    String model = llm.loadModel("/path/to/model.gguf");
    var options = LlamaFFMChatOptions.builder().maxTokens(500).build();
    var chatModel = new LlamaFFMChatModel(llm, model, options);

    String answer = ChatClient.create(chatModel)
        .prompt("Why is the sky blue?")
        .call()
        .content();
    System.out.println(answer);
}
```

## Tool Calling

Give tools to `ChatClient`, or set them in `LlamaFFMChatOptions`:

```java
class Clock {
    @Tool(description = "Get the current time")
    String now() {
        return LocalTime.now().toString();
    }
}

ChatClient.create(chatModel)
    .prompt("What time is it?")
    .tools(new Clock())
    .call()
    .content();
```

As in other Spring AI 2 models, `LlamaFFMChatModel` returns the model's tool calls and `ChatClient` runs them. Calling the model directly does not execute tools.

`stream` sends the answer as it is written, also with tools. Text that could be the start of a tool call, such as JSON or a code block, arrives in one piece at the end.

Small models sometimes call the same tool over and over. With the starter, a reply can call each tool 10 times. To change that, set `spring.ai.tools.limits.max-calls-per-tool-default`. Without the starter, Spring AI's own limit of 40 applies.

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

## Large Mixture of Experts Models

To run a model such as Qwen4 35B-A3B on a GPU that is too small for it, keep its experts in RAM:

```properties
spring.ai.llamaffm.chat.gpu-layers=99
spring.ai.llamaffm.chat.cpu-moe=true
spring.ai.llamaffm.chat.moe-cache-mib=4096
spring.ai.llamaffm.chat.pool-size=1
```

`moe-cache-mib` keeps the most used experts on the GPU as well. It is experimental, and each of the `pool-size` contexts has its own cache. The [LlamaFFM README](https://github.com/Utilitron/LlamaFFM) has the details. Without the starter, set these on `ModelConfig`.

## Finish Reasons and Token Usage

A `ChatResponse` says why the reply ended and how many tokens it took:

```java
ChatResponse response = chatModel.call(new Prompt("Why is the sky blue?"));
response.getResult().getMetadata().getFinishReason(); // STOP, LENGTH or TOOL_CALLS
response.getMetadata().getUsage().getTotalTokens();
```

When streaming, the last `ChatResponse` has them. `LENGTH` means that the reply reached `maxTokens` or filled the context.

## Embeddings

With the starter, set `spring.ai.llamaffm.embedding.model-path`. Without it, load an embedding model with embeddings turned on:

```java
String model = llm.loadModel("/path/to/embedding-model.gguf",
    ModelConfig.Builder.create().embeddings(true).build());
float[] vector = new LlamaFFMEmbeddingModel(llm, model).embed("Hello");
```

## Tests

`mvn test` needs `LLAMA_LIB_PATH` set to `libllama.so` for the chat model tests, which are skipped without it. No model file is needed.

## License

[MIT](LICENSE)
