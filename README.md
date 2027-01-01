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
| `temperature`, `top-p`, `top-k`, `min-p`, `greedy`, `seed`, `max-tokens`, `stop-sequences` | Replies, under `spring.ai.llamaffm.chat` |
| `dimensions`, `truncate` | Embeddings, under `spring.ai.llamaffm.embedding` |

`pool-size` is the number of requests that can run at once, 4 by default. Each one takes memory for its own context.

If the app has starters for several providers, choose this one with `spring.ai.model.chat=llamaffm` and `spring.ai.model.embedding=llamaffm`. To configure a model in another way, declare your own `LlamaFFMChatModel` or `LlamaFFMEmbeddingModel` bean, which replaces the automatic one.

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
