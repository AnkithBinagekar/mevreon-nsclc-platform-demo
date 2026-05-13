import { useStore } from '../store/useStore';
import { Menu } from 'lucide-react';
import PatientCard from './PatientCard';
import SurvivalPlot from './SurvivalPlot';

export default function Dashboard() {
  const { selectedPatients, sidebarOpen, toggleSidebar } = useStore();

  return (
    <main className="flex-1 p-8 overflow-y-auto bg-[#0f172a]">
      <div className="max-w-7xl mx-auto">
        
        {/* Streamlit Headers with Toggle Button */}
        <div className="flex items-start gap-4 mb-4">
          {!sidebarOpen && (
            <button 
              onClick={toggleSidebar} 
              className="mt-1.5 p-2 bg-[#1e2329] border border-slate-700 rounded-md text-slate-400 hover:text-white hover:bg-slate-700 transition-colors shadow-lg"
            >
              <Menu size={20} />
            </button>
          )}
          <div>
            <h1 className="text-3xl font-bold mb-2 text-white">
              Mevreon NSCLC Stage-2 Demo — Multimodal Fusion →<br/> PFS/OS Forecast
            </h1>
            <p className="text-sm text-slate-400 mb-10 max-w-4xl">
              Prototype on TCGA-LUAD style inputs. The demo value is end-to-end fusion (imaging + omics + mutations + clinical/biospecimen) and survival forecasting with evidence surfaced alongside the curves.
            </p>
          </div>
        </div>
        
        {selectedPatients.length === 0 ? (
          <div className="text-slate-500 p-8 text-center border border-dashed border-slate-700 rounded-lg">
            Please select a patient from the sidebar.
          </div>
        ) : (
          /* Exact Streamlit 2-Column Layout */
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-10">
            
            {/* Left Column: Patient Card */}
            <div className="xl:col-span-5 space-y-8">
              <h2 className="text-xl font-bold text-white mb-4">Patient card & evidence</h2>
              {selectedPatients.map(id => (
                <PatientCard key={id} patientId={id} />
              ))}
            </div>

            {/* Right Column: Forecast & Talk Track */}
            <div className="xl:col-span-7">
              <SurvivalPlot />
            </div>

          </div>
        )}
        
      </div>
    </main>
  );
}