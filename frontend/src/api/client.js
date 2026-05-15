import axios from 'axios';

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ||  'http://127.0.0.1:8000', // Fallback to localhost if env variable is not set 
  headers: {
    // This exact header tells ngrok to bypass the HTML warning screen!
    'ngrok-skip-browser-warning': 'true', 
    'Content-Type': 'application/json'
  }
});