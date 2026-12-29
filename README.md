# LlamaFFM-SpringAI
LlamaFFM SpringAI Adapter

## Requirements
- JDK 22 or later
- Spring AI 2.1.x (built against 2.1.1). For Spring AI 1.1.x, use the `release/1.x` branch.
- [LlamaFFM](https://github.com/Utilitron/LlamaFFM) installed locally with `mvn install`, and the llama.cpp build its README names

## Maven dependency
Not yet on Maven Central. Run `mvn install` in this repository, then add:

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM-SpringAI</artifactId>
    <version>2.1.0</version>
</dependency>
```

## Tool calling
Give tools to `ChatClient`, or set them in `LlamaFFMChatOptions`. As in other Spring AI 2 models, `LlamaFFMChatModel` returns the model's tool calls and `ChatClient` runs them. Calling the model directly does not execute tools.

## Tests
`mvn test` needs `LLAMA_LIB_PATH` set to `libllama.so` for the chat model tests, which are skipped without it. No model file is needed.
