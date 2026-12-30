# LlamaFFM-SpringAI
LlamaFFM SpringAI Adapter

## Requirements
- JDK 22 or later
- Spring AI 2.1.x (built against 2.1.1). For Spring AI 1.1.x, use the `release/1.x` branch.
- [LlamaFFM 1.0.0](https://github.com/Utilitron/LlamaFFM/releases/tag/v1.0.0), and the llama.cpp build it needs (b13741)

## Maven dependency
Not on Maven Central yet. Install LlamaFFM 1.0.0 as its release page describes. Then download `LlamaFFM-SpringAI-2.1.0.jar` from the [2.1.0 release](https://github.com/Utilitron/LlamaFFM-SpringAI/releases/tag/v2.1.0) and add it to your local Maven repository:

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

To build the next version, `2.1.1-SNAPSHOT`, run `mvn install` in this repository.

## Tool calling
Give tools to `ChatClient`, or set them in `LlamaFFMChatOptions`. As in other Spring AI 2 models, `LlamaFFMChatModel` returns the model's tool calls and `ChatClient` runs them. Calling the model directly does not execute tools.

## Tests
`mvn test` needs `LLAMA_LIB_PATH` set to `libllama.so` for the chat model tests, which are skipped without it. No model file is needed.
