// server.js - OpenAI to NVIDIA NIM API Proxy
const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json({ limit: '500mb' }));
app.use(express.urlencoded({ limit: '500mb', extended: true }));

const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;

const SHOW_REASONING = true;       // show reasoning inside <think> tags
const ENABLE_THINKING_MODE = true; // request thinking from the model
const HEARTBEAT_MS = 15000;

const MODEL_MAPPING = {
  'kimi': 'moonshotai/kimi-k3.1-pro',
  'stepfun': 'stepfun-ai/step-5-preview',
  'mistral': 'mistralai/mistral-large-4-1t-a52b',
  'deepseek': 'deepseek-ai/deepseek-v4.1-flash',
  'glm': 'z-ai/glm-5.4',
  'minimax': 'minimaxai/minimax-m3.1-flash',
  'gemini-pro': 'qwen/qwen3-next-80b-a3b-thinking'
};

// Thinking is requested for these; a 400 triggers one retry without it
const THINKING_CAPABLE_MODELS = [
  ...Object.values(MODEL_MAPPING),
  'moonshotai/kimi-k2.7-code',
  'deepseek-ai/deepseek-v3.2',
  'deepseek-ai/deepseek-v4-pro'
];

app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'OpenAI to NVIDIA NIM Proxy',
    reasoning_display: SHOW_REASONING,
    thinking_mode: ENABLE_THINKING_MODE
  });
});

app.get('/v1/models', (req, res) => {
  res.json({
    object: 'list',
    data: Object.keys(MODEL_MAPPING).map(id => ({
      id,
      object: 'model',
      created: Math.floor(Date.now() / 1000),
      owned_by: 'nvidia-nim-proxy'
    }))
  });
});

app.post('/v1/chat/completions', async (req, res) => {
  const { model, messages, temperature, max_tokens, stream } = req.body;
  const abort = new AbortController();
  let heartbeat;

  res.on('close', () => {
    clearInterval(heartbeat);
    abort.abort();
  });

  try {
    if (stream) {
      res.setHeader('Content-Type', 'text/event-stream');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('X-Accel-Buffering', 'no');
      res.flushHeaders();

      // A real data chunk, because some frontends ignore SSE comments
      const ping = () => res.write(`data: ${JSON.stringify({
        id: 'chatcmpl-keepalive',
        object: 'chat.completion.chunk',
        created: Math.floor(Date.now() / 1000),
        model,
        choices: [{ index: 0, delta: { content: '' }, finish_reason: null }]
      })}\n\n`);
      ping();
      heartbeat = setInterval(ping, HEARTBEAT_MS);
    }

    const nimModel = MODEL_MAPPING[model] || model;
    const request = {
      model: nimModel,
      messages,
      temperature: temperature ?? 0.85,
      max_tokens: max_tokens || 9024,
      stream: !!stream
    };
    const send = body => axios.post(`${NIM_API_BASE}/chat/completions`, body, {
      headers: { Authorization: `Bearer ${NIM_API_KEY}` },
      responseType: stream ? 'stream' : 'json',
      maxBodyLength: Infinity,
      maxContentLength: Infinity,
      timeout: 6000000,
      signal: abort.signal
    });

    let response;
    if (ENABLE_THINKING_MODE && THINKING_CAPABLE_MODELS.includes(nimModel)) {
      try {
        response = await send({
          ...request,
          chat_template_kwargs: { thinking: true, enable_thinking: true }
        });
      } catch (e) {
        if (e.response?.status !== 400) throw e;
        e.response.data?.destroy?.();
        response = await send(request);
      }
    } else {
      response = await send(request);
    }

    if (!stream) {
      const choices = response.data.choices.map(choice => {
        const msg = choice.message || {};
        const reasoning = msg.reasoning_content || msg.reasoning;
        let content = msg.content || '';
        if (SHOW_REASONING && reasoning) {
          content = `<think>\n${reasoning}\n</think>\n\n${content}`;
        }
        const message = { role: msg.role, content };
        if (msg.tool_calls) message.tool_calls = msg.tool_calls;
        return { index: choice.index, message, finish_reason: choice.finish_reason };
      });
      return res.json({ ...response.data, model, choices });
    }

    let buffer = '';
    let thinking = false;
    response.data.setEncoding('utf8');

    response.data.on('data', chunk => {
      buffer += chunk;
      const lines = buffer.split('\n');
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') {
          res.write('data: [DONE]\n\n');
          continue;
        }
        try {
          const data = JSON.parse(payload);
          const choice = data.choices?.[0];
          if (choice?.delta) {
            const delta = choice.delta;
            const reasoning = delta.reasoning_content || delta.reasoning;
            let out = '';
            if (SHOW_REASONING && reasoning) {
              if (!thinking) out += '<think>\n';
              thinking = true;
              out += reasoning;
            }
            if (thinking && (delta.content || delta.tool_calls || choice.finish_reason)) {
              out += '\n</think>\n\n';
              thinking = false;
            }
            delta.content = out + (delta.content || '');
            delete delta.reasoning_content;
            delete delta.reasoning;
          }
          res.write(`data: ${JSON.stringify(data)}\n\n`);
        } catch (e) {
          console.error('Bad SSE line:', line);
        }
      }
    });

    const finish = () => {
      clearInterval(heartbeat);
      res.end();
    };
    response.data.on('end', finish);
    response.data.on('error', err => {
      console.error('Stream error:', err.message);
      finish();
    });
  } catch (error) {
    clearInterval(heartbeat);

    let detail = error.response?.data;
    if (detail && typeof detail.on === 'function') {
      let text = '';
      try { for await (const c of detail) text += c; } catch (e) {}
      detail = text;
    }
    console.error('Proxy error:', detail || error.message);

    const status = error.response?.status || (error.code === 'ECONNABORTED' ? 504 : 500);
    const body = { error: { message: error.message, code: status, nim_detail: detail || null } };

    if (res.headersSent) {
      res.write(`data: ${JSON.stringify(body)}\n\n`);
      res.end();
    } else {
      res.status(status).json(body);
    }
  }
});

app.all('*', (req, res) => {
  res.status(404).json({
    error: { message: `Endpoint ${req.path} not found`, type: 'invalid_request_error', code: 404 }
  });
});

app.listen(PORT, () => {
  console.log(`OpenAI to NVIDIA NIM Proxy running on port ${PORT}`);
  console.log(`Reasoning display: ${SHOW_REASONING ? 'ENABLED' : 'DISABLED'}`);
});
