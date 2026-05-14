import { useEffect, useState, useRef } from 'react';
import { api } from '../api/client';
import { useStore } from '../store/useStore';
import { ChevronDown, X, XCircle, ChevronLeft } from 'lucide-react';

export default function Sidebar() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  //const [showScenarios, setShowScenarios] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef(null);
  
 const { mode, setMode, selectedPatients, togglePatient, showScenarios, setShowScenarios, overrides, clearOverrides, sidebarOpen, toggleSidebar } = useStore();
  useEffect(() => {
    // We no longer need to mock the data! The backend sends the exact objects we need.
    api.get('/patients').then(res => {
      setPatients(res.data.patients);
    });

    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) setDropdownOpen(false);
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const filteredPatients = patients.filter(p => p.id.toLowerCase().includes(search.toLowerCase()));

  // Get unselected patients for the dropdown menu
  const availablePatients = patients.filter(p => !selectedPatients.includes(p.id));

return (
    <div className={`fixed md:relative z-50 h-screen bg-[#1e2329] border-slate-700 flex flex-col shrink-0 transition-all duration-300 ease-in-out overflow-hidden ${sidebarOpen ? 'w-[85vw] sm:w-[340px] border-r shadow-2xl md:shadow-none' : 'w-0 border-r-0'}`}>
      
      {/* Inner fixed-width container prevents content squishing during animation */}
      <div className="w-[85vw] sm:w-[340px] h-full flex flex-col overflow-y-auto custom-scrollbar font-sans text-sm">
        
        {/* Streamlit Data / Model Section (With Close Button) */}
        <div className="p-5 border-b border-slate-700/50">
          <div className="flex justify-between items-center mb-4">
            <h3 className="font-bold text-white text-[15px]">Data / Model</h3>
            <button onClick={toggleSidebar} className="text-slate-400 hover:text-white transition-colors p-1 rounded-md hover:bg-slate-700">
              <ChevronLeft size={18} />
            </button>
          </div>
          
          <div className="mb-4">
          <label className="text-[13px] text-white mb-1.5 block">Features CSV</label>
          <div className="bg-[#111418] text-slate-300 p-2 rounded border border-slate-700 truncate text-[13px]">
           D:\Mevreon.ai Internship\nsclc_demo_stage2\data_out\luad_features_with_imaging.csv
          </div>
        </div>
        <div>
          <label className="text-[13px] text-white mb-1.5 block">Model checkpoint</label>
          <div className="bg-[#111418] text-slate-300 p-2 rounded border border-slate-700 truncate text-[13px]">
            D:\Mevreon.ai Internship\nsclc_demo_stage2\models\fno_survival_stage2_pfs_os.pt
          </div>
        </div>
      </div>

      {/* Patient Selection Section */}
      <div className="p-5 flex-1 pb-20">
        <h3 className="font-bold text-white mb-4 text-[15px]">Patient selection</h3>

        <div className="mb-5">
          <label className="text-[13px] text-white block mb-2">Mode</label>
          <div className="flex flex-col gap-2.5">
            <label className="flex items-center gap-2 cursor-pointer text-white">
              <input type="radio" checked={mode === 'Single patient'} onChange={() => {setMode('Single patient'); clearOverrides();}} className="accent-[#ff4b4b] w-4 h-4" />
              Single patient
            </label>
            <label className="flex items-center gap-2 cursor-pointer text-white">
              <input type="radio" checked={mode === 'Compare patients'} onChange={() => setMode('Compare patients')} className="accent-[#ff4b4b] w-4 h-4" />
              Compare patients
            </label>
          </div>
        </div>

        <div className="mb-5">
          <label className="text-[13px] text-white block mb-1.5">Search patient_id (contains)</label>
          <input 
            type="text" value={search} onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[#111418] border border-slate-700 rounded-md px-3 py-2 text-white focus:outline-none focus:border-[#ff4b4b]"
          />
        </div>

        {/* Streamlit Data Table (View Only) */}
        <div className="border border-slate-700 rounded-md bg-[#111418] overflow-hidden mb-6">
          <div className="overflow-x-auto custom-scrollbar">
            <div className="flex min-w-max text-[11px] text-slate-400 font-bold p-2 border-b border-slate-700 bg-[#1e2329] gap-3">
              <span className="w-6 text-right pr-1"></span>
              <span className="w-24">patient_id</span>
              <span className="w-12">split</span>
              <span className="w-16 text-right">pfi_days</span>
              <span className="w-16 text-right">pfi_event</span>
              <span className="w-16 text-right">os_days</span>
              <span className="w-16 text-right">os_event</span>
            </div>
            <div className="max-h-48 overflow-y-auto">
              {filteredPatients.map((p, idx) => (
                <div key={p.id} className="flex min-w-max text-[12px] p-2 border-b border-slate-800 text-slate-300 gap-3">
                  <span className="w-6 text-right pr-1 text-slate-500 text-[11px]">{idx}</span>
                  <span className="w-24 font-mono">{p.id}</span>
                  <span className="w-12">{p.split}</span>
                  <span className="w-16 text-right">{p.pfi_days !== null ? p.pfi_days : 'N/A'}</span>
                  <span className="w-16 text-right">{p.pfi_event !== null ? p.pfi_event : 'N/A'}</span>
                  <span className="w-16 text-right">{p.os_days !== null ? p.os_days : 'N/A'}</span>
                  <span className="w-16 text-right">{p.os_event !== null ? p.os_event : 'N/A'}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* --- THE CUSTOM STREAMLIT MULTI-SELECT DROPDOWN --- */}
        <div className="relative mb-8" ref={dropdownRef}>
          <label className="text-[13px] text-white block mb-2 font-bold">
            {mode === 'Single patient' ? 'Select a patient' : 'Select up to 4 patients'}
          </label>
          
          <div 
            className="min-h-[42px] w-full bg-[#111418] border border-slate-700 rounded-md p-1.5 flex flex-wrap gap-1.5 items-center cursor-pointer hover:border-slate-500 transition-colors"
            onClick={() => setDropdownOpen(!dropdownOpen)}
          >
            {/* The Red Tags */}
            {selectedPatients.map(id => (
              <span 
                key={id} 
                className="bg-[#ff4b4b] text-white text-[13px] px-2.5 py-1 rounded flex items-center gap-1.5 shadow-sm"
                onClick={(e) => { e.stopPropagation(); togglePatient(id); }}
              >
                {id} <X size={14} className="hover:text-red-200" />
              </span>
            ))}
            
            <div className="flex-1 min-w-[20px]"></div>
            
            {/* Icons on the right */}
            <div className="flex items-center gap-1 text-slate-400 pr-1">
              {selectedPatients.length > 0 && (
                <XCircle size={16} className="hover:text-white cursor-pointer mr-1" onClick={(e) => { e.stopPropagation(); /* In a full app, this clears array */ }} />
              )}
              <ChevronDown size={18} />
            </div>
          </div>

          {/* The Dropdown Menu */}
          {dropdownOpen && (
            <div className="absolute top-full left-0 w-full bg-[#262c36] border border-slate-600 rounded-md mt-1 z-50 shadow-xl overflow-hidden py-1">
               {mode === 'Compare patients' && <div className="px-3 py-2 text-[13px] text-slate-400 bg-[#1e2329] border-b border-slate-700">Select all</div>}
               <div className="max-h-56 overflow-y-auto">
                 {availablePatients.map(p => (
                   <div
                     key={p.id}
                     className="px-4 py-2 text-[14px] text-slate-200 hover:bg-[#ff4b4b] hover:text-white cursor-pointer transition-colors"
                     onClick={() => { togglePatient(p.id); if (mode === 'Single patient') setDropdownOpen(false); }}
                   >
                     {p.id}
                   </div>
                 ))}
                 {availablePatients.length === 0 && <div className="px-4 py-2 text-[14px] text-slate-500">No options</div>}
               </div>
            </div>
          )}
        </div>

        {/* What-If Checkbox */}
        <div className="border-t border-slate-700/50 pt-6">
          <label className="flex items-center gap-2 cursor-pointer text-white">
            <input 
              type="checkbox" 
              checked={showScenarios} 
              onChange={(e) => setShowScenarios(e.target.checked)} 
              className="accent-[#ff4b4b] w-4 h-4 rounded-sm" 
            />
            <span className="text-[14px]">Enable scenario toggling (what-if)</span>
          </label>
        

         
        </div>

      </div>
    </div>
    </div>
  );
}