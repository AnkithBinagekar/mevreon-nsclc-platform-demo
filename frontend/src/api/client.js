import axios from 'axios';

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL,
  headers: {
    // This exact header tells ngrok to bypass the HTML warning screen!
    'ngrok-skip-browser-warning': 'true', 
    'Content-Type': 'application/json'
  }
});