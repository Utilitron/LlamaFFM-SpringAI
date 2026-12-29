package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.List;

/**
 * Generic fallback parser
 */
public class GenericParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = ToolCallJson.afterTags(output, "<function_call>");
        return calls.isEmpty() ? ToolCallJson.bare(output) : calls;
    }
}
