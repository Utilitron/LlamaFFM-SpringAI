# LlamaFFM-SpringAI
LlamaFFM SpringAI Adapter

## Requirements
- JDK 22 or later
- Spring AI 1.1.x (built against 1.1.8)
- [LlamaFFM 1.0.0](https://github.com/Utilitron/LlamaFFM/releases/tag/v1.0.0), and the llama.cpp build it needs (b13741)

## Maven dependency
Not on Maven Central yet. Install LlamaFFM 1.0.0 as its release page describes. Then download `LlamaFFM-SpringAI-1.1.0.jar` from the [1.1.0 release](https://github.com/Utilitron/LlamaFFM-SpringAI/releases/tag/v1.1.0) and add it to your local Maven repository:

```bash
mvn org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file -Dfile=LlamaFFM-SpringAI-1.1.0.jar
```

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI</artifactId>
    <version>1.1.0</version>
</dependency>
```

To build the next version, `1.1.1-SNAPSHOT`, run `mvn install` in this repository. It needs LlamaFFM `1.1.0-SNAPSHOT`, built the same way from its `main` branch.

## Spring Boot starter
The next version, `1.1.1-SNAPSHOT`, has a starter. Until it is released, run `mvn install` in [LlamaFFM](https://github.com/Utilitron/LlamaFFM) and then in this repository, and add:

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI-Starter</artifactId>
    <version>1.1.1-SNAPSHOT</version>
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

## Finish reasons and token usage

From `1.1.1-SNAPSHOT` on, a `ChatResponse` says why the reply ended and how many tokens it took:

```java
ChatResponse response = chatModel.call(new Prompt("Why is the sky blue?"));
response.getResult().getMetadata().getFinishReason(); // STOP, LENGTH or TOOL_CALLS
response.getMetadata().getUsage().getTotalTokens();
```

When streaming, the last `ChatResponse` has them. `LENGTH` means that the reply reached `maxTokens` or filled the context.

With tools, the usage covers all of the model's replies.

## Streaming with tools
From `1.1.1-SNAPSHOT` on, `stream` runs tools like `call` does. The answer is streamed, but text that could be the start of a tool call, such as JSON or a code block, arrives in one piece at the end. To run tools yourself, turn `internalToolExecutionEnabled` off, and both methods return the model's tool calls.
