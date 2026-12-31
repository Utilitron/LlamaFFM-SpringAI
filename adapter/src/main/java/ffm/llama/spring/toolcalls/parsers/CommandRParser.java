package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.List;

/**
 * Command-R (Cohere)
 */
public class CommandRParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        return ToolCallJson.afterTags(output, "<|START_ACTION|>");
    }
}
