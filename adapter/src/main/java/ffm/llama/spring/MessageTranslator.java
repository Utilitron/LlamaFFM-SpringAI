package ffm.llama.spring;

import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.message.ToolMessage;
import ffm.llama.message.LlmMessage;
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
                .flatMap(message -> translateSingle(message).stream())
                .toList();
    }

    /**
     * Translate a single message to the service interface.
     * A tool message carries one response per tool call, and each becomes its own message.
     */
    private static List<LlmMessage> translateSingle(Message message) {
        if (message instanceof ToolResponseMessage toolMsg) {
            return toolMsg.getResponses().stream()
                    .<LlmMessage>map(response -> new ToolMessage(
                            MessageRole.TOOL,
                            response.id(),
                            response.name(),
                            response.responseData()
                    ))
                    .toList();
        }

        // Convert Spring AI MessageType to our MessageRole
        MessageRole role = mapMessageType(message.getMessageType());
        // An assistant message that only calls tools has no text
        String text = message.getText();
        return List.of(new ChatMessage(role, text != null ? text : ""));
    }

    /**
     * Map Spring AI MessageType to MessageRole
     */
    private static MessageRole mapMessageType(MessageType messageType) {
        return switch (messageType) {
            case SYSTEM -> MessageRole.SYSTEM;
            case USER -> MessageRole.USER;
            case ASSISTANT -> MessageRole.ASSISTANT;
            case TOOL -> MessageRole.TOOL;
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
        return switch (message.role()) {
            case SYSTEM -> new SystemMessage(message.content());
            case USER -> new UserMessage(message.content());
            case ASSISTANT -> new AssistantMessage(message.content());
            case TOOL -> {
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