package ffm.llama.spring.toolcalls;

import ffm.llama.spring.toolcalls.parsers.*;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class ToolCallParserTest {

    private static final String NESTED = "{\"filter\":{\"city\":\"Oslo }\"},\"days\":[1,2]}";
    private static final String CALL = "{\"name\": \"get-weather\", \"arguments\": " + NESTED + "}";
    private static final List<ToolCall> EXPECTED = List.of(new ToolCall("get-weather", NESTED));

    @Test
    @DisplayName("Mistral: named and array formats, nested arguments, no closing tag")
    void shouldParseMistral() {
        ToolCallParser parser = new MistralParser();
        assertEquals(EXPECTED, parser.parseToolCalls("[TOOL_CALLS]get-weather[ARGS]" + NESTED));
        assertEquals(EXPECTED, parser.parseToolCalls("[TOOL_CALLS]get-weather[CALL_ID]abc123def[ARGS]" + NESTED));
        assertEquals(EXPECTED, parser.parseToolCalls("[TOOL_CALLS] [" + CALL + "]"));
        assertEquals(EXPECTED, parser.parseToolCalls("[TOOL_CALLS][" + CALL + "][/TOOL_CALLS]"));
        assertEquals(List.of(new ToolCall("a", "{}"), new ToolCall("b", "{}")),
                parser.parseToolCalls("[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}"));
        assertEquals(List.of(), parser.parseToolCalls("[TOOL_CALLS]a[ARGS]{\"city\": \"Os"));
        assertEquals(List.of(), parser.parseToolCalls("The answer is {\"a\": 1}"));
    }

    @Test
    @DisplayName("ChatML: tags, code blocks and bare JSON")
    void shouldParseChatML() {
        ToolCallParser parser = new ChatMLParser();
        assertEquals(EXPECTED, parser.parseToolCalls("<tool_call>\n" + CALL + "\n</tool_call>"));
        assertEquals(EXPECTED, parser.parseToolCalls("<tool_call>\n" + CALL));
        assertEquals(EXPECTED, parser.parseToolCalls("Sure:\n```json\n" + CALL + "\n```"));
        assertEquals(EXPECTED, parser.parseToolCalls(CALL));
        assertEquals(List.of(new ToolCall("now", "{}")), parser.parseToolCalls("<tool_call>{\"name\": \"now\"}</tool_call>"));
        assertEquals(List.of(), parser.parseToolCalls("{\"name\": \"Erik\", \"age\": 3}"));
    }

    @Test
    @DisplayName("Llama 3: function tags and its own JSON format")
    void shouldParseLlama3() {
        ToolCallParser parser = new Llama3Parser();
        assertEquals(EXPECTED, parser.parseToolCalls("<function=get-weather>" + NESTED + "</function>"));
        assertEquals(EXPECTED, parser.parseToolCalls("<|python_tag|>" + CALL.replace("arguments", "parameters")));
        assertEquals(List.of(), parser.parseToolCalls("Hello"));
    }

    @Test
    @DisplayName("Generic: tags, and arguments written as a string")
    void shouldParseGeneric() {
        ToolCallParser parser = new GenericParser();
        assertEquals(EXPECTED, parser.parseToolCalls("<function_call>" + CALL + "</function_call>"));
        assertEquals(List.of(new ToolCall("a", "{\"b\":1}")),
                parser.parseToolCalls("<function_call>{\"name\": \"a\", \"arguments\": \"{\\\"b\\\":1}\"}</function_call>"));
    }
}
