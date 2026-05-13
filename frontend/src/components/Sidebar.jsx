import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { useStore } from '../store/useStore';
import { SlidersHorizontal, RotateCcw } from 'lucide-react';

export default function Sidebar() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  
  // Pull our new override functions from the store
  const { mode, setMode, selectedPatients, togglePatient, overrides, setOverride, clearOverrides } = useStore();

  useEffect(() => {
    api.get('/patients')
      .then(res => setPatients(res.data.patients))
      .catch(err => console.error("Failed to fetch patients:", err));
  }, []);

  const filteredPatients = patients.filter(p => p.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="w-80 h-screen bg-panel border-r border-slate-700 flex flex-col shrink-0">
      
      {/* Upper Section: Patient Selection */}
      <div className="p-4 flex-1 flex flex-col min-h-0">
        <h2 className="text-xl font-bold mb-6 text-white">Patient Selection</h2>

        <div className="flex gap-4 mb-6 text-sm">
          <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white transition-colors">
            <input type="radio" checked={mode === 'Single patient'} onChange={() => setMode('Single patient')} className="accent-accent" />
            Single patient
          </label>
          <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white transition-colors">
            <input type="radio" checked={mode === 'Compare patients'} onChange={() => setMode('Compare patients')} className="accent-accent" />
            Compare
          </label>
        </div>

        <input 
          type="text" placeholder="Search patient_id..." value={search} onChange={(e) => setSearch(e.target.value)}
          className="w-full bg-dark border border-slate-600 rounded px-3 py-2 text-sm text-white mb-4 focus:outline-none focus:border-accent"
        />

        <div className="flex-1 overflow-y-auto space-y-2 pr-2">
          {filteredPatients.map(id => {
            const isSelected = selectedPatients.includes(id);
            return (
              <button
                key={id} onClick={() => togglePatient(id)}
                className={`w-full text-left px-3 py-2 rounded text-sm transition-all duration-200 ${
                  isSelected ? 'bg-accent text-white font-medium shadow-lg shadow-accent/20' : 'bg-dark text-slate-300 hover:bg-slate-700'
                }`}
              >
                {id}
              </button>
            )
          })}
        </div>
      </div>

      {/* Lower Section: What-If Scenarios */}
      <div className="p-4 border-t border-slate-700 bg-slate-800/50">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <SlidersHorizontal size={16} className="text-accent" /> 
            What-If Scenarios
          </h3>
          <button onClick={clearOverrides} className="text-slate-400 hover:text-accent transition-colors" title="Reset Simulation">
            <RotateCcw size={14} />
          </button>
        </div>

        <div className="space-y-4">
          {/* Slider 1: Tumor Volume */}
          <div>
            <div className="flex justify-between text-xs text-slate-400 mb-1">
              <span>Simulated Tumor Vol (mL)</span>
              <span className="font-mono text-accent">{overrides['tumor_volume_ml'] || 'Base'}</span>
            </div>
            <input 
              type="range" min="0" max="500" step="5"
              value={overrides['tumor_volume_ml'] || 0}
              onChange={(e) => setOverride('tumor_volume_ml', parseFloat(e.target.value))}
              className="w-full accent-accent h-1.5 bg-dark rounded-lg appearance-none cursor-pointer"
            />
          </div>

          {/* Slider 2: Age */}
          <div>
            <div className="flex justify-between text-xs text-slate-400 mb-1">
              <span>Simulated Age at Dx</span>
              <span className="font-mono text-accent">{overrides['age_at_dx_years'] || 'Base'}</span>
            </div>
            <input 
              type="range" min="30" max="90" step="1"
              value={overrides['age_at_dx_years'] || 30}
              onChange={(e) => setOverride('age_at_dx_years', parseFloat(e.target.value))}
              className="w-full accent-accent h-1.5 bg-dark rounded-lg appearance-none cursor-pointer"
            />
          </div>
        </div>
      </div>
      
    </div>
  );
}