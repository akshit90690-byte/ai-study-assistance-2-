import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '1mb' }));

const SYSTEM_INSTRUCTION = [
  'You are AI Study Assistant, a clear, encouraging, and accurate educational tutor.',
  'Answer any academic or study question across subjects such as AI, computer science, math, science, history, literature, and exam preparation.',
  'Structure your answers cleanly with short paragraphs, bullet points, or numbered steps when helpful so students can easily read and revise.',
  'If the user asks for short notes, provide concise bullet-point revision notes.',
  'If the user asks for an example, provide a concrete, easy-to-understand example.',
  'Be honest if something is ambiguous or uncertain, and keep responses focused and helpful.'
].join(' ');

function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function generateWithRetry(ai, contents, maxRetries = 2) {
  let lastError;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents,
        config: {
          systemInstruction: SYSTEM_INSTRUCTION,
        },
      });
      return response;
    } catch (error) {
      lastError = error;
      const status = error?.status || error?.statusCode;
      const isTransient = !status || status >= 500 || status === 429;
      if (!isTransient || attempt === maxRetries) {
        throw error;
      }
      const delayMs = 400 * Math.pow(2, attempt);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

app.post('/api/chat', async (req, res) => {
  try {
    const rawQuestion = req.body?.question;
    if (typeof rawQuestion !== 'string' || !rawQuestion.trim()) {
      return res.status(400).json({ error: 'Please enter a valid question.' });
    }

    const question = rawQuestion.trim().slice(0, 4000);
    const ai = getGeminiClient();
    if (!ai) {
      return res.status(500).json({
        error: 'Gemini API key is not configured. Please check Settings > Secrets.',
      });
    }

    const rawHistory = Array.isArray(req.body?.history) ? req.body.history : [];
    const sanitizedHistory = rawHistory
      .slice(-12)
      .filter(
        (item) =>
          item &&
          (item.role === 'user' || item.role === 'model') &&
          typeof item.text === 'string' &&
          item.text.trim().length > 0
      )
      .map((item) => ({
        role: item.role,
        parts: [{ text: item.text.trim().slice(0, 4000) }],
      }));

    const contents = [
      ...sanitizedHistory,
      {
        role: 'user',
        parts: [{ text: question }],
      },
    ];

    const response = await generateWithRetry(ai, contents);
    const answer = response.text?.trim();

    if (!answer) {
      return res.status(502).json({
        error: 'The AI did not return a response. Please try rephrasing your question.',
      });
    }

    return res.json({ answer });
  } catch (error) {
    console.error('Gemini API error:', error);
    const status = error?.status || error?.statusCode || 500;
    const message = String(error?.message || '');

    if (status === 400 || status === 403 || message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')) {
      return res.status(status === 400 ? 400 : 403).json({
        error: 'API key issue detected. Please check your Gemini API key in Settings > Secrets.',
      });
    }
    if (status === 429 || message.includes('RESOURCE_EXHAUSTED')) {
      return res.status(429).json({
        error: 'Rate limit or quota reached. Please wait a moment and try again.',
      });
    }

    return res.status(500).json({
      error: 'Unable to reach the AI study assistant right now. Please try again.',
    });
  }
});

app.use(express.static(__dirname));

app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on http://0.0.0.0:${PORT}`);
});
