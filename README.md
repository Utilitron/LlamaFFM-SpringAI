# LlamaFFM-SpringAI

**Use local GGUF models in Spring AI, running on llama.cpp inside your JVM. No separate server process.**

[![Release](https://img.shields.io/github/v/release/Utilitron/LlamaFFM-SpringAI)](https://github.com/Utilitron/LlamaFFM-SpringAI/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

LlamaFFM-SpringAI provides a Spring AI `ChatModel` and `EmbeddingModel` on top of [LlamaFFM](https://github.com/Utilitron/LlamaFFM), which calls llama.cpp from Java without JNI.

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

- **Chat**, all at once or streamed
- **Tool calling** through `ChatClient`
- **Embeddings** for vector stores and RAG

## Which Version Do I Need?

| Spring AI | LlamaFFM-SpringAI | Branch |
|-----------|-------------------|--------|
| 2.1.x (built against 2.1.1) | [2.1.0](https://github.com/Utilitron/LlamaFFM-SpringAI/releases/tag/v2.1.0) | `main` |
| 1.1.x (built against 1.1.8) | [1.1.0](https://github.com/Utilitron/LlamaFFM-SpringAI/releases/tag/v1.1.0) | `release/1.x` |

Both need JDK 22 or later.

## Installation

**1. Set up LlamaFFM 1.0.0 and llama.cpp build b13741.** Follow the [LlamaFFM quick start](https://github.com/Utilitron/LlamaFFM#quick-start) to check that they work, then [add LlamaFFM to your local Maven repository](https://github.com/Utilitron/LlamaFFM#add-it-to-your-project).

**2. Add the adapter.** It is not on Maven Central yet. Download `LlamaFFM-SpringAI-2.1.0.jar` from the [2.1.0 release](https://github.com/Utilitron/LlamaFFM-SpringAI/releases/tag/v2.1.0) and install it the same way:

```bash
mvn org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file -Dfile=LlamaFFM-SpringAI-2.1.0.jar
```

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI</artifactId>
    <version>2.1.0</version>
</dependency>
```

To build the next version, `2.1.1-SNAPSHOT`, run `mvn install` in this repository. It needs LlamaFFM `1.1.0-SNAPSHOT`, built the same way from its `main` branch.

## Using It in a Spring Boot App

The next version, `2.1.1-SNAPSHOT`, has a starter. Until it is released, run `mvn install` in [LlamaFFM](https://github.com/Utilitron/LlamaFFM) and then in this repository, and add:

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI-Starter</artifactId>
    <version>2.1.1-SNAPSHOT</version>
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
| `temperature`, `top-p`, `top-k`, `min-p`, `greedy`, `seed`, `max-tokens`, `stop-sequences` | Replies, under `spring.ai.llamaffm.chat` |
| `dimensions`, `truncate` | Embeddings, under `spring.ai.llamaffm.embedding` |

`pool-size` is the number of requests that can run at once, 4 by default. Each one takes memory for its own context.

If the app has starters for several providers, choose this one with `spring.ai.model.chat=llamaffm` and `spring.ai.model.embedding=llamaffm`. To configure a model in another way, declare your own `LlamaFFMChatModel` or `LlamaFFMEmbeddingModel` bean, which replaces the automatic one.

### Without the Starter

In 2.1.0, declare the beans yourself:

```java
@Configuration
class LlamaConfig {

    @Bean
    LlmService llmService() {
        return new LlmService();
    }

    @Bean
    LlamaFFMChatModel chatModel(LlmService llm) {
        String model = llm.loadModel("/path/to/model.gguf");
        return new LlamaFFMChatModel(llm, model, LlamaFFMChatOptions.builder().maxTokens(500).build());
    }
}
```

Spring closes `LlmService` when the app stops, which frees the model.

Set `maxTokens`. Without it, a model that never ends its reply keeps generating.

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

From `2.1.1-SNAPSHOT` on, `stream` sends the answer as it is written, also with tools. Text that could be the start of a tool call, such as JSON or a code block, arrives in one piece at the end. In 2.1.0, a streamed reply with tools always arrives in one piece.

Small models sometimes call the same tool over and over. With the starter, a reply can call each tool 10 times. To change that, set `spring.ai.tools.limits.max-calls-per-tool-default`. Without the starter, Spring AI's own limit of 40 applies.

## Finish Reasons and Token Usage

From `2.1.1-SNAPSHOT` on, a `ChatResponse` says why the reply ended and how many tokens it took:

```java
ChatResponse response = chatModel.call(new Prompt("Why is the sky blue?"));
response.getResult().getMetadata().getFinishReason(); // STOP, LENGTH or TOOL_CALLS
response.getMetadata().getUsage().getTotalTokens();
```

When streaming, the last `ChatResponse` has them. `LENGTH` means that the reply reached `maxTokens` or filled the context.

## Embeddings

Load an embedding model with embeddings turned on:

```java
String model = llm.loadModel("/path/to/embedding-model.gguf",
    ModelConfig.Builder.create().embeddings(true).build());
float[] vector = new LlamaFFMEmbeddingModel(llm, model).embed("Hello");
```

## Tests

`mvn test` needs `LLAMA_LIB_PATH` set to `libllama.so` for the chat model tests, which are skipped without it. No model file is needed.

## License

[MIT](LICENSE)
