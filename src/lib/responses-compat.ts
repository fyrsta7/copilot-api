import type {
  ResponseInputContent,
  ResponseInputItem,
  ResponseInputMessage,
  ResponsesPayload,
} from "~/lib/types/responses"

export const OPENAI_CODEX_ENCRYPTED_CONTENT_PREFIX = "gAAAAAB"

export type ResponsesReasoningTarget =
  "copilot-responses" | "codex-responses" | "provider-responses"

export const isOpenAICodexEncryptedContent = (value: unknown): boolean =>
  typeof value === "string"
  && value.startsWith(OPENAI_CODEX_ENCRYPTED_CONTENT_PREFIX)

export const isCompatibleNativeReasoningForTarget = (
  item: ResponseInputItem,
  target: ResponsesReasoningTarget,
): boolean => {
  if (typeof item !== "object" || item === null || item.type !== "reasoning") {
    return true
  }

  const encryptedContent = (item as { encrypted_content?: unknown })
    .encrypted_content

  if (target === "copilot-responses") {
    return !isOpenAICodexEncryptedContent(encryptedContent)
  }

  if (target === "codex-responses") {
    return isOpenAICodexEncryptedContent(encryptedContent)
  }

  return true
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

export const convertSyntheticFunctionCallOutputToMessage = (
  item: unknown,
): ResponseInputMessage | null => {
  if (!isRecord(item) || item.type !== "function_call_output") {
    return null
  }

  const callId = item.call_id
  if (typeof callId === "string" && callId.trim().length > 0) {
    return null
  }

  const { name, namespace, output } = item
  if (
    typeof namespace !== "string"
    || namespace.trim().length === 0
    || typeof name !== "string"
    || name.trim().length === 0
  ) {
    return null
  }

  if (typeof output === "string") {
    const isThreadMessage =
      namespace === "codex_app" && name === "send_message_to_thread"
    const trimmed = output.trim()
    const isAlreadyTagWrapped = trimmed.startsWith("<") && trimmed.endsWith(">")
    const text =
      isThreadMessage || isAlreadyTagWrapped ? output : (
        `<external_${name}>${output}</external_${name}>`
      )

    return {
      type: "message",
      role: "user",
      content: [{ type: "input_text", text }],
    }
  }

  if (Array.isArray(output)) {
    const content: Array<ResponseInputContent> =
      output.length > 0 ?
        (output as Array<ResponseInputContent>)
      : [
          {
            type: "input_text",
            text: `<external_${name}></external_${name}>`,
          },
        ]

    return {
      type: "message",
      role: "user",
      content,
    }
  }

  return null
}

export const normalizeSyntheticFunctionCallOutputs = (
  payload: ResponsesPayload,
): number => {
  if (!Array.isArray(payload.input)) {
    return 0
  }

  let normalizedCount = 0
  payload.input = payload.input.map((item) => {
    const converted = convertSyntheticFunctionCallOutputToMessage(item)
    if (!converted) {
      return item
    }
    normalizedCount += 1
    return converted
  })

  return normalizedCount
}
