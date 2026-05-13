import { create } from 'zustand';

export const useStore = create((set) => ({
  mode: 'Single patient',
  setMode: (mode) => set({ mode }),
  
  // --- NEW: Sidebar Toggle State ---
  sidebarOpen: true,
  toggleSidebar: () => set((state) => ({ sidebarOpen: !state.sidebarOpen })),
// --- NEW: Toggle State for the Checkbox ---
  showScenarios: false,
  setShowScenarios: (val) => set({ showScenarios: val }),

  selectedPatients: [],
  togglePatient: (patientId) => set((state) => {
    if (state.mode === 'Single patient') {
      return { selectedPatients: [patientId] };
    }
    
    const exists = state.selectedPatients.includes(patientId);
    if (exists) {
      return { selectedPatients: state.selectedPatients.filter(id => id !== patientId) };
    }
    if (state.selectedPatients.length < 4) {
      return { selectedPatients: [...state.selectedPatients, patientId] };
    }
    return state;
  }),

// --- NEW: Global memory for the AI outputs ---
  aiPredictions: [],
  setAiPredictions: (preds) => set({ aiPredictions: preds }),

  // --- NEW: The What-If Scenario State ---
  overrides: {},
  setOverride: (key, value) => set((state) => ({
    overrides: {
      ...state.overrides,
      [key]: value
    }
  })),
  clearOverrides: () => set({ overrides: {} })
}));

