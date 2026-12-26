import { describe, expect, test } from "bun:test"

import { resolveUndiciTransportTimeouts } from "~/lib/timeout-dispatcher"
import type { AnthropicMessagesPayload } from "~/lib/types/anthropic"
import { appendTrailingAssistantContinuationMessage } from "~/routes/messages/preprocess"
import type { ResponsesPayload } from "~/lib/types/responses"
import {
  markMessagesReasoningId,
  resolveToolDescriptor,
  translateResponsesToMessages,
} from "~/routes/responses/messages-translation"
import {
  filterReasoningForTransport,
  normalizeSyntheticFunctionCallOutputs,
} from "~/routes/responses/utils"
import { buildCodexResponsesWebSocketPayload } from "~/services/codex/create-responses"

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

  test("filterReasoningForTransport isolates Codex, Copilot, and Messages encrypted reasoning bidirectionally", () => {
    const makeInput = (): ResponsesPayload["input"] => [
      {
        id: "rs_codex_1",
        type: "reasoning",
        summary: [],
        encrypted_content: "gAAAAABp0codexFernetTokenExample==",
      },
      {
        id: "rs_copilot_1",
        type: "reasoning",
        summary: [],
        encrypted_content: "Aany7W6wCopilotEncryptedBlobExample",
      },
      {
        id: markMessagesReasoningId("rs_msg_1"),
        type: "reasoning",
        summary: [],
        encrypted_content: "claude-or-gemini-signature",
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "Continue" }],
      },
    ]

    const copilotPayload: ResponsesPayload = {
      model: "gpt-6.2-sol",
      input: makeInput(),
    }
    filterReasoningForTransport(copilotPayload, false, "copilot-responses")
    expect(
      Array.isArray(copilotPayload.input) ?
        copilotPayload.input
          .filter((item) => item.type === "reasoning")
          .map((item) => item.id)
      : [],
    ).toEqual(["rs_copilot_1"])

    const codexPayload: ResponsesPayload = {
      model: "gpt-6.2-sol",
      input: makeInput(),
    }
    filterReasoningForTransport(codexPayload, false, "codex-responses")
    expect(
      Array.isArray(codexPayload.input) ?
        codexPayload.input
          .filter((item) => item.type === "reasoning")
          .map((item) => item.id)
      : [],
    ).toEqual(["rs_codex_1"])

    const messagesPayload: ResponsesPayload = {
      model: "gemini-4-neon",
      input: makeInput(),
    }
    filterReasoningForTransport(messagesPayload, true)
    expect(
      Array.isArray(messagesPayload.input) ?
        messagesPayload.input
          .filter((item) => item.type === "reasoning")
          .map((item) => item.id)
      : [],
    ).toEqual([markMessagesReasoningId("rs_msg_1")])
  })

  test("buildCodexResponsesWebSocketPayload strips foreign Copilot and Messages reasoning even when instructions are present", () => {
    const wsPayload = buildCodexResponsesWebSocketPayload({
      model: "gpt-6.2-sol",
      instructions: "Follow instructions.",
      stream: true,
      input: [
        {
          id: "rs_codex_ok",
          type: "reasoning",
          summary: [],
          encrypted_content: "gAAAAABp0codexValidToken==",
        },
        {
          id: "rs_copilot_foreign",
          type: "reasoning",
          summary: [],
          encrypted_content: "bbG1foreignCopilotBlob79o=",
        },
        {
          id: markMessagesReasoningId("rs_messages_foreign"),
          type: "reasoning",
          summary: [],
          encrypted_content: "gAAAAABspoofedMessagesId==",
        },
        {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: "Hi" }],
        },
      ],
    })

    expect(Array.isArray(wsPayload.input)).toBe(true)
    if (Array.isArray(wsPayload.input)) {
      expect(
        wsPayload.input
          .filter((item) => item.type === "reasoning")
          .map((item) => item.id),
      ).toEqual(["rs_codex_ok"])
    }
  })

  test("normalizeSyntheticFunctionCallOutputs and translateResponsesToMessages handle ambient outputs without call_id", () => {
    const payload = {
      model: "gemini-4-neon",
      input: [
        {
          type: "function_call_output",
          namespace: "agent",
          name: "browser_tabs",
          output: '<in-app-browser-context count="0"/>',
        },
        {
          type: "function_call_output",
          namespace: "agent",
          name: "codex_apps_open_page",
          output: "Page body text",
        },
        {
          type: "function_call_output",
          namespace: "codex_app",
          name: "send_message_to_thread",
          output: "Cross-thread ping",
        },
        {
          type: "function_call_output",
          namespace: "agent",
          name: "codex_apps_selected_page_part_1_of_1",
          output: [{ type: "input_text", text: "Selected page chunk" }],
        },
        {
          type: "function_call_output",
          call_id: "call_real_1",
          output: "real tool result",
        },
        {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: "Answer me" }],
        },
      ],
    } as unknown as ResponsesPayload

    const clonedForDirectTranslation = structuredClone(payload)
    const count = normalizeSyntheticFunctionCallOutputs(payload)
    expect(count).toBe(4)
    expect(payload.input).toEqual([
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: '<in-app-browser-context count="0"/>' },
        ],
      },
      {
        type: "message",
        role: "user",
        content: [
          {
            type: "input_text",
            text: "<external_codex_apps_open_page>Page body text</external_codex_apps_open_page>",
          },
        ],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "Cross-thread ping" }],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "Selected page chunk" }],
      },
      {
        type: "function_call_output",
        call_id: "call_real_1",
        output: "real tool result",
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "Answer me" }],
      },
    ])

    const directTranslated = translateResponsesToMessages(
      clonedForDirectTranslation,
      { model: "gemini-4-neon" },
    )
    const userText = directTranslated.messagesPayload.messages
      .flatMap((m) =>
        m.role === "user" && Array.isArray(m.content) ? m.content : [],
      )
      .filter((b) => b.type === "text")
      .map((b) => b.text)
      .join("\n")
    expect(userText).toContain('<in-app-browser-context count="0"/>')
    expect(userText).toContain(
      "<external_codex_apps_open_page>Page body text</external_codex_apps_open_page>",
    )
    expect(userText).toContain("Cross-thread ping")
    expect(userText).toContain("Selected page chunk")

    expect(() =>
      translateResponsesToMessages(
        {
          model: "gemini-4-neon",
          input: [
            {
              type: "function_call_output",
              output: "missing call_id and no ambient namespace",
            },
          ],
        },
        { model: "gemini-4-neon" },
      ),
    ).toThrow("function_call_output.call_id is required")
  })
})
