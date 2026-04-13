package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.List;

public interface ToolCallParser {

    /**
     * Parse tool calls from model output
     */
    List<ToolCall> parseToolCalls(String output);

}
