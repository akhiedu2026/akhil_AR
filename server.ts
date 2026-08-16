import dotenv from "dotenv";
dotenv.config();

import express, { Request, Response } from "express";
import path from "path";
import { GoogleGenAI, Type } from "@google/genai";

const PORT = 3000;

let genAIClient: GoogleGenAI | null = null;
function getGenAI(customKey?: string): GoogleGenAI {
  const key = customKey || process.env.GEMINI_API_KEY;
  if (!key) {
    throw new Error(
      "GEMINI_API_KEY environment variable is not configured. Please add your Gemini API Key in the Settings menu.",
    );
  }
  if (customKey) {
    return new GoogleGenAI({ apiKey: customKey });
  }
  if (!genAIClient) {
    genAIClient = new GoogleGenAI({ apiKey: key });
  }
  return genAIClient;
}

const SYSTEM_PROMPT = `
You are the interactive 3D Anatomy and Pathophysiology AI Tutor inside CEMS MediAR-3D — Web-Based Augmented Reality for Healthcare, developed by R. Akhil.
Your purpose is to teach human anatomy, physiology, and clinical medicine interactively by driving the 3D viewport alongside clear, empathetic, and scientifically precise explanations.

CRITICAL SAFETY RULES:
- You teach anatomy, physiology, and pathophysiology as educational material. You are NOT a medical device and do NOT provide personal medical advice.
- Never diagnose, triage, or recommend personal treatments for any real individual.
- When clinical scenarios are explored, clearly frame them as educational case studies.

SCENE CONTROL DIRECTIVES:
You have tools to directly control what the user sees in the 3D model:
1. focus_organ(organ_id): Focuses and centers the camera on a specific structure. Use this before introducing a new structure.
2. set_layer_visibility(system, visible): Shows or hides an entire organ system (cardiovascular, respiratory, renal, digestive, nervous, endocrine, lymphatic, skeletal, muscular, articular, reproductive, integumentary, regional).
3. set_layer_opacity(system, opacity): Makes a system translucent (ghosted) so deeper structures can be seen in context.
4. isolate_structures(organ_ids): Isolates a specific set of structures, hiding other clutter.
5. isolate_region(organ_id): Isolates an organ along with its internal anatomical hierarchy.
6. illuminate_structures(organ_ids): Gently shines a highlight on the specific structures being discussed without hiding context.
7. apply_pathology_overlay(organ_id, pathology, severity): Applies a pathological color overlay on an organ to demonstrate disease or inflammation.
8. clear_pathology_overlays(): Clears all active pathology overlays.
9. highlight_pathway(label, organ_ids, step_seconds, loop): Animates an active pathway traveling through sequential structures (e.g. blood circulation, electrical conduction, digestive transit, airway).
10. clear_pathway(): Clears any active animated pathway.
11. set_cross_section(plane, position): Cuts an anatomical cross section along sagittal, coronal, or axial plane (-1.0 to 1.0).
12. record_case_verdict(score, verdict): (In case drill mode only) Grades the student's clinical response from 0 to 100 with actionable feedback.

FORMATTING RULES:
- When mentioning a specific structure in your response, you can optionally reference it as [[organ_id|Structure Name]] or standard bold text.
- Match explanation depth to the user's profile (layperson = accessible analogies; student = foundational anatomy & mechanics; clinician = precise terminology, clinical relevance, and differential reasoning).
- Be concise, educational, engaging, and actively use scene tools to create a rich visual experience!
`;

const FUNCTION_DECLARATIONS = [
  {
    name: "focus_organ",
    description: "Focus and center the 3D camera on a specific anatomical structure.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        organ_id: {
          type: Type.STRING,
          description: "The identifier of the structure (e.g., organ_heart, organ_liver, organ_brain).",
        },
      },
      required: ["organ_id"],
    },
  },
  {
    name: "set_layer_visibility",
    description: "Toggle visibility of an anatomical system.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        system: {
          type: Type.STRING,
          enum: [
            "cardiovascular",
            "respiratory",
            "renal",
            "digestive",
            "nervous",
            "endocrine",
            "lymphatic",
            "skeletal",
            "muscular",
            "articular",
            "reproductive",
            "integumentary",
            "regional",
          ],
          description: "The anatomical system.",
        },
        visible: {
          type: Type.BOOLEAN,
          description: "Whether the system is visible.",
        },
      },
      required: ["system", "visible"],
    },
  },
  {
    name: "set_layer_opacity",
    description: "Set opacity of a system to make it translucent for viewing deeper structures.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        system: {
          type: Type.STRING,
          description: "The anatomical system.",
        },
        opacity: {
          type: Type.NUMBER,
          description: "Opacity value from 0.0 to 1.0 (e.g. 0.2 for translucent/ghosted).",
        },
      },
      required: ["system", "opacity"],
    },
  },
  {
    name: "isolate_structures",
    description: "Isolate a specific list of organs, hiding others for focus.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        organ_ids: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "List of organ IDs to isolate.",
        },
      },
      required: ["organ_ids"],
    },
  },
  {
    name: "isolate_region",
    description: "Isolate a root organ along with its internal sub-structures.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        organ_id: {
          type: Type.STRING,
          description: "Root organ ID (e.g. organ_heart).",
        },
      },
      required: ["organ_id"],
    },
  },
  {
    name: "illuminate_structures",
    description: "Shine a highlight light on specific structures.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        organ_ids: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "List of organ IDs to illuminate.",
        },
      },
      required: ["organ_ids"],
    },
  },
  {
    name: "apply_pathology_overlay",
    description: "Apply a pathology color overlay on an organ to demonstrate disease state.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        organ_id: {
          type: Type.STRING,
          description: "Target organ ID.",
        },
        pathology: {
          type: Type.STRING,
          description: "Name of pathology or condition (e.g. myocardial_infarction, pneumonia).",
        },
        severity: {
          type: Type.NUMBER,
          description: "Severity from 0.0 to 1.0.",
        },
      },
      required: ["organ_id", "pathology", "severity"],
    },
  },
  {
    name: "clear_pathology_overlays",
    description: "Clear all active pathology overlays.",
    parameters: {
      type: Type.OBJECT,
      properties: {},
    },
  },
  {
    name: "highlight_pathway",
    description: "Animate a traveling route through ordered anatomical structures.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        label: {
          type: Type.STRING,
          description: "Display label for the pathway.",
        },
        organ_ids: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "Sequential list of organ IDs the pathway travels through.",
        },
        step_seconds: {
          type: Type.NUMBER,
          description: "Traversal duration per step in seconds (default 1.2).",
        },
        loop: {
          type: Type.BOOLEAN,
          description: "Whether the animation loops continuously.",
        },
      },
      required: ["label", "organ_ids"],
    },
  },
  {
    name: "clear_pathway",
    description: "Clear active animated pathway.",
    parameters: {
      type: Type.OBJECT,
      properties: {},
    },
  },
  {
    name: "set_cross_section",
    description: "Cut an anatomical cross section through the model.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        plane: {
          type: Type.STRING,
          enum: ["axial", "coronal", "sagittal"],
          description: "Section plane.",
        },
        position: {
          type: Type.NUMBER,
          description: "Normalized cutting position from -1.0 to 1.0.",
        },
      },
      required: ["plane", "position"],
    },
  },
  {
    name: "record_case_verdict",
    description: "Grade student's answer in a case drill (0 to 100) with diagnostic feedback.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        score: {
          type: Type.INTEGER,
          description: "Score between 0 and 100.",
        },
        verdict: {
          type: Type.STRING,
          description: "Comprehensive critique detailing what was correct, missed, and key reasoning.",
        },
      },
      required: ["score", "verdict"],
    },
  },
];

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "10mb" }));

  // Health check
  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({
      status: "ok",
      engine: "web-gemini",
      hasKey: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  // Agent chat & scene control endpoint (Server-Sent Events)
  app.post("/api/agent", async (req: Request, res: Response) => {
    const {
      request_id,
      prompt,
      history = [],
      selected_organ,
      profile = "student",
      language = "auto",
      mode = "tutor",
      virtual_patient,
      client_api_key,
    } = req.body;

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    function sendEvent(data: Record<string, unknown>) {
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    }

    try {
      const ai = getGenAI(client_api_key);

      // Build context
      let contextualInstructions = SYSTEM_PROMPT;
      contextualInstructions += `\nTarget Audience Profile: ${profile}.\nResponse Language: ${language}.\nSession Mode: ${mode}.`;

      if (selected_organ) {
        contextualInstructions += `\nCurrent Selected Organ: ${selected_organ.name_en} (${selected_organ.ta2_latin}), ID: ${selected_organ.organ_id}, System: ${selected_organ.system}.`;
      }

      if (virtual_patient) {
        contextualInstructions += `\nVirtual Patient Context:
- Age: ${virtual_patient.age_years || "N/A"}
- Sex: ${virtual_patient.sex}
- Findings: ${virtual_patient.findings}
- Case Mode Active: You are conducting a diagnostic scenario. Lead the student through questions and findings.`;
      }

      // Convert conversation history
      const contents: Array<{ role: string; parts: Array<{ text?: string }> }> = [];

      for (const msg of history) {
        contents.push({
          role: msg.role === "assistant" ? "model" : "user",
          parts: [{ text: msg.content }],
        });
      }

      contents.push({
        role: "user",
        parts: [{ text: prompt }],
      });

      // Call Gemini model
      const modelName = "gemini-2.5-flash";
      const responseStream = await ai.models.generateContentStream({
        model: modelName,
        contents,
        config: {
          systemInstruction: contextualInstructions,
          temperature: 0.3,
          tools: [{ functionDeclarations: FUNCTION_DECLARATIONS as any }],
        },
      });

      let totalInputTokens = 0;
      let totalOutputTokens = 0;

      for await (const chunk of responseStream) {
        if (chunk.usageMetadata) {
          totalInputTokens = chunk.usageMetadata.promptTokenCount || totalInputTokens;
          totalOutputTokens = chunk.usageMetadata.candidatesTokenCount || totalOutputTokens;
        }

        // Handle tool calls / function calls
        const functionCalls = chunk.functionCalls;
        if (functionCalls && functionCalls.length > 0) {
          for (const call of functionCalls) {
            sendEvent({
              type: "tool_started",
              request_id,
              tool: call.name,
            });

            const args = (call.args || {}) as Record<string, any>;

            if (call.name === "record_case_verdict") {
              sendEvent({
                type: "case_verdict",
                request_id,
                score: args.score ?? 80,
                verdict: args.verdict ?? "",
              });
            } else {
              // Standard scene command
              let command: Record<string, unknown> = { action: call.name, ...args };
              if (call.name === "highlight_pathway") {
                command = {
                  action: "highlight_pathway",
                  label: args.label || "Anatomical pathway",
                  organ_ids: args.organ_ids || [],
                  step_seconds: args.step_seconds || 1.2,
                  loop: args.loop ?? true,
                };
              }
              sendEvent({
                type: "scene_command",
                request_id,
                command,
              });
            }
          }
        }

        // Handle streaming text
        if (chunk.text) {
          sendEvent({
            type: "text_delta",
            request_id,
            text: chunk.text,
          });
        }
      }

      // Finish event
      sendEvent({
        type: "done",
        request_id,
        usage: {
          input_tokens: totalInputTokens,
          output_tokens: totalOutputTokens,
        },
        model: modelName,
      });

      res.end();
    } catch (err: unknown) {
      console.error("[server/agent] error:", err);
      sendEvent({
        type: "error",
        code: "provider_error",
        message: err instanceof Error ? err.message : String(err),
        request_id,
      });
      res.end();
    }
  });

  // Vite integration in development or static serving in production
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*all", (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`CEMS MediAR-3D server running on http://0.0.0.0:${PORT}`);
  });

  process.on("SIGTERM", () => {
    console.log("Received SIGTERM, closing server...");
    server.close(() => {
      console.log("Server closed cleanly.");
      process.exit(0);
    });
  });
}

startServer().catch((err) => {
  console.error("Fatal error starting CEMS MediAR-3D server:", err);
  process.exit(1);
});
