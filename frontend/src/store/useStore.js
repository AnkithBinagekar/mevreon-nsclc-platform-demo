import { create } from 'zustand';

export const useStore = create((set) => ({
  mode: 'Single patient',
  setMode: (mode) => set({ mode }),
  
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