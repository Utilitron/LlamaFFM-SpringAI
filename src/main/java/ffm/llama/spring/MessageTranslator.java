package ffm.llama.spring;

import ffm.llama.service.LlmService.ChatMessage;
import ffm.llama.service.LlmService.ToolMessage;
import ffm.llama.service.LlmService.LlmMessage;
import org.springframework.ai.chat.messages.*;

import java.util.List;

/**
 * Translates between Spring AI message types and LlmService interface-based format.
 */
public class MessageTranslator {

    /**
     * Translate Spring AI messages to LlmService format
     *
     * @param messages Spring AI message list
     * @return List of objects implementing ffm.llama.service.Message
     */
    public static List<LlmMessage> translate(List<Message> messages) {
        return messages.stream()
                .map(MessageTranslator::translateSingle)
                .toList();
    }

    /**
     * Translate a single message to the service interface
     */
    private static LlmMessage translateSingle(Message message) {
        if (message instanceof ToolResponseMessage toolMsg) {
            ToolResponseMessage.ToolResponse response = toolMsg.getResponses().getFirst();

            return new ToolMessage(
                    "tool",
                    response.id(),
                    response.name(),
                    response.responseData()
            );
        }

        String role = getRoleName(message.getMessageType());
        return new ChatMessage(role, message.getText());
    }

    /**
     * Map Spring AI MessageType to role string
     */
    private static String getRoleName(MessageType messageType) {
        return switch (messageType) {
            case SYSTEM -> "system";
            case USER -> "user";
            case ASSISTANT -> "assistant";
            case TOOL -> "tool";
        };
    }

    /**
     * Translate back from LlmService format to Spring AI
     */
    public static List<Message> translateBack(List<LlmMessage> messages) {
        return messages.stream()
                .map(MessageTranslator::translateBackSingle)
                .toList();
    }

    /**
     * Translate a single message back to Spring AI format
     */
    private static Message translateBackSingle(LlmMessage message) {
        return switch (message.role().toLowerCase()) {
            case "system" -> new SystemMessage(message.content());
            case "user" -> new UserMessage(message.content());
            case "assistant" -> new AssistantMessage(message.content());
            case "tool" -> {
                if (message instanceof ToolMessage tool) {
                    yield ToolResponseMessage.builder()
                            .responses(List.of(
                                    new ToolResponseMessage.ToolResponse(
                                            tool.toolCallId(),
                                            tool.toolName(),
                                            tool.content()
                                    )
                            ))
                            .build();
                }

                yield ToolResponseMessage.builder()
                        .responses(List.of(
                                new ToolResponseMessage.ToolResponse(
                                        "unknown",
                                        "unknown",
                                        message.content()
                                )
                        ))
                        .build();
            }
            default -> new UserMessage(message.content()); // Fallback
        };
    }
}