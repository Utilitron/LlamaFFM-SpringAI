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
        // Granite 3 writes <|tool_call|>, and Granite 4 <tool_call>
        for (String tag : List.of("<function_call>", "<tool_call>", "<|tool_call|>")) {
            List<ToolCall> calls = ToolCallJson.afterTags(output, tag);
            if (!calls.isEmpty()) return calls;
        }
        return ToolCallJson.unmarked(output, toolNames);
    }
}
