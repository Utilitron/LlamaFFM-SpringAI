package ffm.llama.spring.toolcalls;

import ffm.llama.spring.toolcalls.parsers.*;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;

class ToolCallParserTest {

    private static final Set<String> TOOLS = Set.of("get-weather");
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
        ToolCallParser parser = new ChatMLParser(TOOLS);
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
        ToolCallParser parser = new Llama3Parser(TOOLS);
        assertEquals(EXPECTED, parser.parseToolCalls("<function=get-weather>" + NESTED + "</function>"));
        assertEquals(EXPECTED, parser.parseToolCalls("<|python_tag|>" + CALL.replace("arguments", "parameters")));
        assertEquals(EXPECTED, parser.parseToolCalls(CALL.replace("\"name\"", "\"function\"")));
        assertEquals(List.of(), parser.parseToolCalls("Hello"));
    }

    @Test
    @DisplayName("DeepSeek: the formats of R1 and V3.1, and plain JSON")
    void shouldParseDeepSeek() {
        ToolCallParser parser = new DeepSeekParser(TOOLS);
        String begin = "<\uff5ctool\u2581call\u2581begin\uff5c>", sep = "<\uff5ctool\u2581sep\uff5c>", end = "<\uff5ctool\u2581call\u2581end\uff5c>";
        String r1 = begin + "function" + sep + "get-weather\n```json\n" + NESTED + "\n```" + end;
        assertEquals(EXPECTED, parser.parseToolCalls("<\uff5ctool\u2581calls\u2581begin\uff5c>" + r1));
        assertEquals(List.of(EXPECTED.getFirst(), EXPECTED.getFirst()), parser.parseToolCalls(r1 + "\n" + r1));
        assertEquals(EXPECTED, parser.parseToolCalls(begin + "get-weather" + sep + NESTED + end));
        assertEquals(EXPECTED, parser.parseToolCalls(CALL));
        assertEquals(List.of(), parser.parseToolCalls("{\"name\": \"Erik\"}"));
    }

    @Test
    @DisplayName("Thinking text is not searched for calls")
    void shouldIgnoreThinking() {
        assertEquals("\nHi", ToolCallingEngine.withoutThinking("<think>" + CALL + "</think>\nHi"));
        assertEquals("Hi", ToolCallingEngine.withoutThinking("still in the prompt's block</think>Hi"));
        assertEquals("", ToolCallingEngine.withoutThinking("<think>cut off " + CALL));
        assertEquals(CALL, ToolCallingEngine.withoutThinking(CALL));
    }

    @Test
    @DisplayName("Generic: tags, and arguments written as a string")
    void shouldParseGeneric() {
        ToolCallParser parser = new GenericParser(TOOLS);
        assertEquals(EXPECTED, parser.parseToolCalls("<function_call>" + CALL + "</function_call>"));
        assertEquals(EXPECTED, parser.parseToolCalls("<|tool_call|>[" + CALL + "]"));
        assertEquals(EXPECTED, parser.parseToolCalls("<tool_call>\n" + CALL + "\n</tool_call>"));
        assertEquals(EXPECTED, parser.parseToolCalls("```json\n" + CALL + "\n```"));
        assertEquals(List.of(EXPECTED.getFirst(), EXPECTED.getFirst()),
                parser.parseToolCalls("```json\n" + CALL + "\n```\n```json\n" + CALL + "\n```"));
        assertEquals(List.of(), parser.parseToolCalls("For example:\n```json\n" + CALL + "\n```\nThen run it."));
        assertEquals(EXPECTED, parser.parseToolCalls("```tool_code\n" + CALL + "\n```"));
        assertEquals(List.of(), parser.parseToolCalls("```json\n{\"name\": \"backup\"}\n```"));
        assertEquals(List.of(new ToolCall("a", "{\"b\":1}")),
                parser.parseToolCalls("<function_call>{\"name\": \"a\", \"arguments\": \"{\\\"b\\\":1}\"}</function_call>"));
    }

    @Test
    @DisplayName("ChatML: the wrong tags that Qwen2.5-Coder writes, and several calls in one pair of tags")
    void shouldParseQwenVariants() {
        ToolCallParser parser = new ChatMLParser(TOOLS);
        List<ToolCall> two = List.of(EXPECTED.getFirst(), EXPECTED.getFirst());
        assertEquals(EXPECTED, parser.parseToolCalls("<function-call>\n  " + CALL + "\n</function-call>"));
        assertEquals(EXPECTED, parser.parseToolCalls("<tools>\n" + CALL + "\n</tools>"));
        assertEquals(two, parser.parseToolCalls("<response>\n" + CALL + "\n" + CALL + "\n</response>"));
        assertEquals(two, parser.parseToolCalls("<tool_call>[" + CALL + ", " + CALL + "]</tool_call>"));
        assertEquals(two, parser.parseToolCalls(CALL + "\n" + CALL));
        assertEquals(List.of(), parser.parseToolCalls("```json\n{\"name\": \"backup\", \"parameters\": {}}\n```"));
        assertEquals(List.of(), parser.parseToolCalls("<b>{\"name\": \"Erik\"}</b>"));
    }

    @Test
    @DisplayName("Command-R: a list, a list closed with the wrong bracket, and no parameters")
    void shouldParseCommandR() {
        ToolCallParser parser = new CommandRParser();
        String call = "{\"tool_call_id\": \"0\", \"tool_name\": \"get_time\", \"parameters\": {}}";
        List<ToolCall> expected = List.of(new ToolCall("get_time", "{}"));
        assertEquals(expected, parser.parseToolCalls("<|START_ACTION|>[" + call + "]<|END_ACTION|>"));
        assertEquals(expected, parser.parseToolCalls("<|START_ACTION|>[" + call + "}<|END_RESPONSE|>"));
        assertEquals(expected, parser.parseToolCalls("<|START_ACTION|>[{\"tool_name\": \"get_time\"}]<|END_ACTION|>"));
    }
}
