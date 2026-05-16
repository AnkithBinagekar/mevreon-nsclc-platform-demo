import { useStore } from '../store/useStore';
import { Menu } from 'lucide-react';
import PatientCard from './PatientCard';
import SurvivalPlot from './SurvivalPlot';

export default function Dashboard() {
  const { selectedPatients, sidebarOpen, toggleSidebar } = useStore();

  return (
    // 1. Tighter padding (p-3 md:p-5) and transparent background (inherits Deep Canvas from App.jsx)
    <main className="flex-1 p-3 md:p-5 overflow-y-auto overflow-x-hidden bg-transparent w-full relative">
      
      {sidebarOpen && (
        <div 
          className="md:hidden fixed inset-0 bg-black/50 z-40"
          onClick={toggleSidebar}
        />
      )}

      <div className="max-w-7xl mx-auto">
        
        <div className="flex items-start gap-3 md:gap-4 mb-5">
          {!sidebarOpen && (
            <button 
              onClick={toggleSidebar} 
              className="mt-1 md:mt-1.5 p-2 bg-[#1e2329] border border-slate-700 rounded-md text-slate-400 hover:text-white hover:bg-slate-700 transition-colors shadow-lg shrink-0"
            >
              <Menu size={20} />
            </button>
          )}
          <div>
            <h1 className="text-xl sm:text-2xl font-bold mb-1 text-white leading-snug tracking-tight">
              Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast
            </h1>
            <p className="text-[13px] text-slate-400 mb-6 max-w-4xl leading-relaxed">
              Prototype on TCGA-LUAD style inputs. The demo value is end-to-end fusion (imaging + omics + mutations + clinical/biospecimen) and survival forecasting with evidence surfaced alongside the curves.
            </p>
          </div>
        </div>
        
        {selectedPatients.length === 0 ? (
          <div className="text-slate-500 p-8 text-center border border-dashed border-slate-800 rounded-lg text-sm bg-slate-900/30">
            Please select a patient from the sidebar.
          </div>
        ) : (
          // 2. Tighter gap between the left and right columns (gap-4 lg:gap-6)
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 lg:gap-6">
            
            <div className="xl:col-span-5 space-y-6">
              <h2 className="text-[15px] font-bold text-slate-200 mb-2 uppercase tracking-wider">Patient Card & Evidence</h2>
              {selectedPatients.map(id => (
                <PatientCard key={id} patientId={id} />
              ))}
            </div>

            <div className="xl:col-span-7 overflow-hidden w-full">
              <SurvivalPlot />
            </div>

          </div>
        )}
        
      </div>
    </main>
  );
}