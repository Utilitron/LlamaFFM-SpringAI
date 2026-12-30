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

To build the next version, `1.1.1-SNAPSHOT`, run `mvn install` in this repository.
