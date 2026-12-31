package ffm.llama.spring.toolcalls;

/**
 * Record for parsed tool calls
 */
public record ToolCall(String name, String arguments) {}