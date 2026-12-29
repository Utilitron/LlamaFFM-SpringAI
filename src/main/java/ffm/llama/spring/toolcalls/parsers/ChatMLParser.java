package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.List;
import java.util.Set;

/**
 * ChatML (used by many models including Phi, Qwen, etc.)
 */
public class ChatMLParser implements ToolCallParser {

    private final Set<String> toolNames;

    /**
     * @param toolNames names of the offered tools
     */
    public ChatMLParser(Set<String> toolNames) {
        this.toolNames = toolNames;
    }

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = ToolCallJson.afterTags(output, "<tool_call>");
        return calls.isEmpty() ? ToolCallJson.unmarked(output, toolNames) : calls;
    }
}
