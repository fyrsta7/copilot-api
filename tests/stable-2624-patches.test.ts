import { describe, expect, test } from "bun:test"

import { resolveUndiciTransportTimeouts } from "~/lib/timeout-dispatcher"
import type { AnthropicMessagesPayload } from "~/lib/types/anthropic"
import { appendTrailingAssistantContinuationMessage } from "~/routes/messages/preprocess"
import {
  resolveToolDescriptor,
  translateResponsesToMessages,
} from "~/routes/responses/messages-translation"

describe("stable-2.6.24 custom fixes", () => {
  test("resolveUndiciTransportTimeouts keeps Undici socket timeouts above configured lifecycle limits", () => {
    expect(
      resolveUndiciTransportTimeouts({
        headersTimeoutMs: 720_000,
        streamInactivityTimeoutMs: 720_000,
      }),
    ).toEqual({
      headersTimeout: 725_000,
      bodyTimeout: 725_000,
    })

    expect(
      resolveUndiciTransportTimeouts({
        headersTimeoutMs: 60_000,
        streamInactivityTimeoutMs: 60_000,
      }),
    ).toEqual({
      headersTimeout: 305_000,
      bodyTimeout: 305_000,
    })
  })

  test("translateResponsesToMessages uses defaultMaxOutputTokens when max_output_tokens is omitted", () => {
    const withModelLimit = translateResponsesToMessages(
      {
        model: "gemini-4-carbon",
        input: "hello",
      },
      {
        model: "gemini-4-carbon",
        defaultMaxOutputTokens: 65_536,
      },
    )
    expect(withModelLimit.messagesPayload.max_tokens).toBe(65_536)

    const withExplicitLimit = translateResponsesToMessages(
      {
        model: "gemini-4-carbon",
        input: "hello",
        max_output_tokens: 4096,
      },
      {
        model: "gemini-4-carbon",
        defaultMaxOutputTokens: 65_536,
      },
    )
    expect(withExplicitLimit.messagesPayload.max_tokens).toBe(4096)

    const fallback = translateResponsesToMessages(
      {
        model: "gemini-4-carbon",
        input: "hello",
      },
      {
        model: "gemini-4-carbon",
      },
    )
    expect(fallback.messagesPayload.max_tokens).toBe(32_000)
  })

  test("resolveToolDescriptor and translateResponsesToMessages normalize namespace and separator variants", () => {
    const translated = translateResponsesToMessages(
      {
        model: "gemini-4-carbon",
        tools: [
          {
            type: "namespace",
            name: "functions",
            tools: [
              { type: "custom", name: "exec", description: "Run JS" },
              {
                type: "function",
                name: "wait",
                parameters: { type: "object" },
              },
            ],
          },
          {
            type: "namespace",
            name: "collaboration",
            tools: [
              {
                type: "function",
                name: "list",
                parameters: { type: "object" },
              },
            ],
          },
          {
            type: "namespace",
            name: "other_ns",
            tools: [
              {
                type: "function",
                name: "list",
                parameters: { type: "object" },
              },
            ],
          },
        ],
        input: [
          {
            role: "user",
            content: [{ type: "input_text", text: "run" }],
          },
          {
            type: "custom_tool_call",
            call_id: "c1",
            name: "exec",
            input: "text(1)",
          },
          {
            type: "custom_tool_call_output",
            call_id: "c1",
            output: "1",
          },
        ],
      },
      { model: "gemini-4-carbon" },
    )

    expect(resolveToolDescriptor(translated.registry, "exec")).toEqual({
      alias: "functions__exec",
      kind: "custom",
      name: "exec",
      namespace: "functions",
    })
    expect(
      resolveToolDescriptor(translated.registry, "default_api:functions.exec"),
    ).toEqual({
      alias: "functions__exec",
      kind: "custom",
      name: "exec",
      namespace: "functions",
    })
    expect(resolveToolDescriptor(translated.registry, "list")).toEqual({
      alias: "list",
      kind: "function",
      name: "list",
    })

    const assistantMsg = translated.messagesPayload.messages.find(
      (m) => m.role === "assistant",
    )
    expect(assistantMsg).toBeDefined()
    expect(Array.isArray(assistantMsg?.content)).toBe(true)
    if (Array.isArray(assistantMsg?.content)) {
      const toolUse = assistantMsg.content.find((b) => b.type === "tool_use")
      expect(toolUse?.type === "tool_use" ? toolUse.name : undefined).toBe(
        "functions__exec",
      )
    }
  })

  test("appendTrailingAssistantContinuationMessage handles Gemini and Claude retries safely", () => {
    const geminiPayload: AnthropicMessagesPayload = {
      model: "gemini-4-carbon",
      max_tokens: 1024,
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: [{ type: "text", text: "partial" }] },
      ],
    }
    expect(appendTrailingAssistantContinuationMessage(geminiPayload)).toBe(true)
    expect(geminiPayload.messages.at(-1)).toEqual({
      role: "user",
      content: [{ type: "text", text: "Please continue." }],
    })

    const geminiWithToolUse: AnthropicMessagesPayload = {
      model: "gemini-4-carbon",
      max_tokens: 1024,
      messages: [
        { role: "user", content: "hi" },
        {
          role: "assistant",
          content: [{ type: "tool_use", id: "c1", name: "exec", input: {} }],
        },
      ],
    }
    expect(appendTrailingAssistantContinuationMessage(geminiWithToolUse)).toBe(
      false,
    )
    expect(geminiWithToolUse.messages).toHaveLength(2)

    const gptPayload: AnthropicMessagesPayload = {
      model: "gpt-6-astra",
      max_tokens: 1024,
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: "partial" },
      ],
    }
    expect(appendTrailingAssistantContinuationMessage(gptPayload)).toBe(false)
    expect(gptPayload.messages).toHaveLength(2)
  })
})
