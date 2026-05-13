import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { useStore } from '../store/useStore';

export default function Sidebar() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  const [showScenarios, setShowScenarios] = useState(false);
  
  const { mode, setMode, selectedPatients, togglePatient, overrides, setOverride, clearOverrides } = useStore();

  useEffect(() => {
    api.get('/patients').then(res => {
      // In a real app, this would return an array of objects. For now, we mock the table data.
      const formatted = res.data.patients.map(id => ({ id, split: 'TRAIN', pfi_days: Math.floor(Math.random() * 3000) + 200 }));
      setPatients(formatted);
    });
  }, []);

  const filteredPatients = patients.filter(p => p.id.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="w-[340px] h-screen bg-[#111827] border-r border-slate-800 flex flex-col shrink-0 overflow-y-auto text-sm">
      
      {/* Streamlit Data/Model Section */}
      <div className="p-4 border-b border-slate-800">
        <h3 className="font-bold text-white mb-4">Data / Model</h3>
        <div className="mb-4">
          <label className="text-xs text-slate-400 mb-1 block">Features CSV</label>
          <div className="bg-[#1f2937] text-slate-300 p-2 rounded border border-slate-700 truncate text-xs">
            D:\Mevreon.ai Internship\nsclc_demo_...
          </div>
        </div>
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Model checkpoint</label>
          <div className="bg-[#1f2937] text-slate-300 p-2 rounded border border-slate-700 truncate text-xs">
            D:\Mevreon.ai Internship\nsclc_demo_...
          </div>
        </div>
      </div>

      {/* Patient Selection Section */}
      <div className="p-4 flex-1">
        <h3 className="font-bold text-white mb-4">Patient selection</h3>

        <div className="mb-4">
          <label className="text-xs text-slate-400 block mb-2">Mode</label>
          <div className="flex flex-col gap-2">
            <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white">
              <input type="radio" checked={mode === 'Single patient'} onChange={() => setMode('Single patient')} className="accent-red-500" />
              Single patient
            </label>
            <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white">
              <input type="radio" checked={mode === 'Compare patients'} onChange={() => setMode('Compare patients')} className="accent-red-500" />
              Compare patients
            </label>
          </div>
        </div>

        <div className="mb-4">
          <label className="text-xs text-slate-400 block mb-1">Search patient_id (contains)</label>
          <input 
            type="text" value={search} onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[#1f2937] border border-slate-700 rounded px-3 py-1.5 text-white focus:outline-none focus:border-red-500"
          />
        </div>

        {/* Streamlit Style Patient Table */}
        <div className="border border-slate-700 rounded bg-[#1f2937] overflow-hidden mb-6">
          <div className="flex text-xs text-slate-400 font-bold p-2 border-b border-slate-700 bg-[#111827]">
            <span className="flex-1">patient_id</span>
            <span className="w-12 text-center">split</span>
            <span className="w-16 text-right">pfi_days</span>
          </div>
          <div className="max-h-48 overflow-y-auto">
            {filteredPatients.map((p, idx) => (
              <div 
                key={p.id} onClick={() => togglePatient(p.id)}
                className={`flex text-xs p-2 cursor-pointer border-b border-slate-700/50 hover:bg-slate-700 ${selectedPatients.includes(p.id) ? 'bg-slate-700 text-white' : 'text-slate-300'}`}
              >
                <span className="w-4 text-slate-500">{idx}</span>
                <span className="flex-1 font-mono">{p.id}</span>
                <span className="w-12 text-center">{p.split}</span>
                <span className="w-16 text-right">{p.pfi_days}</span>
              </div>
            ))}
          </div>
        </div>

        {/* What-If Toggle */}
        <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white mt-4">
          <input type="checkbox" checked={showScenarios} onChange={(e) => setShowScenarios(e.target.checked)} className="accent-red-500 rounded" />
          Enable scenario toggling (what-if)
        </label>

        {showScenarios && (
          <div className="mt-4 p-4 bg-[#1f2937] rounded border border-slate-700 space-y-4">
             <div>
                <label className="text-xs text-slate-400 flex justify-between">Tumor Vol (mL) <span>{overrides['tumor_volume_ml'] || 'Base'}</span></label>
                <input type="range" min="0" max="500" step="5" value={overrides['tumor_volume_ml'] || 0} onChange={(e) => setOverride('tumor_volume_ml', parseFloat(e.target.value))} className="w-full accent-red-500" />
             </div>
             <div>
                <label className="text-xs text-slate-400 flex justify-between">Age at Dx <span>{overrides['age_at_dx_years'] || 'Base'}</span></label>
                <input type="range" min="30" max="90" step="1" value={overrides['age_at_dx_years'] || 30} onChange={(e) => setOverride('age_at_dx_years', parseFloat(e.target.value))} className="w-full accent-red-500" />
             </div>
             <button onClick={clearOverrides} className="text-xs text-red-400 hover:text-red-300">Reset Scenarios</button>
          </div>
        )}
      </div>
    </div>
  );
}