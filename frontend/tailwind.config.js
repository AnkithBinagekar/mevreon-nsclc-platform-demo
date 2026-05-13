/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class', 
  theme: {
    extend: {
      colors: {
        dark: '#0f172a',     
        panel: '#1e293b',    
        accent: '#ef4444',   
      }
    },
  },
  plugins: [],
}