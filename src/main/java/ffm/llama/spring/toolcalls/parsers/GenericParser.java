package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.List;
import java.util.Set;

/**
 * Generic fallback parser
 */
public class GenericParser implements ToolCallParser {

    private final Set<String> toolNames;

    /**
     * @param toolNames names of the offered tools
     */
    public GenericParser(Set<String> toolNames) {
        this.toolNames = toolNames;
    }

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = ToolCallJson.afterTags(output, "<function_call>");
        return calls.isEmpty() ? ToolCallJson.bare(output, toolNames) : calls;
    }
}
