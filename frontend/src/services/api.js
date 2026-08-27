import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
});

export const getHealth = async () => {
  const res = await api.get('/health');
  return res.data;
};

export const getSamples = async () => {
  const res = await api.get('/samples');
  return res.data;
};

export const analyzeUploadedVideo = async (file, onUploadProgress) => {
  const formData = new FormData();
  formData.append('file', file);
  const res = await api.post('/analyze', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress,
  });
  return res.data;
};

export const analyzeSampleVideo = async (sampleId) => {
  const res = await api.post('/analyze-sample', { sample_id: sampleId });
  return res.data;
};

export const getEvaluationMetrics = async () => {
  const res = await api.get('/evaluate');
  return res.data;
};

export const getSessionResult = async (sessionId) => {
  const res = await api.get(`/session/${sessionId}`);
  return res.data;
};
