/*
*	Copyright (C) 2026 openEMS contributors
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <cmath>
#include <stdexcept>
#include "engine_ext_periodic.h"
#include "operator_ext_periodic.h"

using std::cerr;
using std::endl;

Engine_Ext_Periodic::Engine_Ext_Periodic(Operator_Ext_Periodic* op_ext) : Engine_Extension(op_ext)
{
	m_Op_pbc = op_ext;
	m_Eng_sc = NULL;
	m_ny   = m_Op_pbc->m_ny;
	m_nyP  = m_Op_pbc->m_nyP;
	m_nyPP = m_Op_pbc->m_nyPP;
	m_LineNr_max = m_Op_pbc->m_LineNr_max;
	m_numLines[0] = m_Op_pbc->m_numLines[0];
	m_numLines[1] = m_Op_pbc->m_numLines[1];
	m_cos = cos(m_Op_pbc->m_phase);
	m_sin = sin(m_Op_pbc->m_phase);

	// Must run BEFORE the UPML in the (forward-ordered) post-update phase, so that
	// stateful absorbers complete their recursion on Bloch-consistent wrap planes.
	m_Priority = ENG_EXT_PRIO_UPML + 1e5;
}

Engine_Ext_Periodic::~Engine_Ext_Periodic()
{
}

void Engine_Ext_Periodic::SetEngine(Engine* eng)
{
	m_Eng = eng;
	m_Eng_sc = dynamic_cast<Engine_SineCosine*>(eng);
	if (m_Eng_sc==NULL)
		throw std::runtime_error("Engine_Ext_Periodic: periodic boundary requires the sine-cosine dual-grid engine!");
}

void Engine_Ext_Periodic::WrapVoltages()
{
	// The min-face (index 0) tangential E-update is clamped by the interior kernel and is
	// therefore invalid; the max-face (index N-1) E-update is a full, valid update. Enforce
	// E(min) = E(max) * exp(+j*phase), with (A + jB) the complex field:
	//   A(min) = A(max)*cos - B(max)*sin
	//   B(min) = B(max)*cos + A(max)*sin
	unsigned int pos_min[3] = {0,0,0};
	unsigned int pos_max[3] = {0,0,0};
	pos_min[m_ny] = 0;
	pos_max[m_ny] = m_LineNr_max;

	const int comps[2] = {m_nyP, m_nyPP};
	for (unsigned int i=0; i<m_numLines[0]; ++i)
	{
		pos_min[m_nyP] = i;
		pos_max[m_nyP] = i;
		for (unsigned int j=0; j<m_numLines[1]; ++j)
		{
			pos_min[m_nyPP] = j;
			pos_max[m_nyPP] = j;
			for (int c=0; c<2; ++c)
			{
				unsigned int comp = comps[c];
				FDTD_FLOAT aA = m_Eng_sc->Engine::GetVolt(comp, pos_max);
				FDTD_FLOAT aB = m_Eng_sc->GetVoltB(comp, pos_max);
				m_Eng_sc->Engine::SetVolt(comp, pos_min, aA*m_cos - aB*m_sin);
				m_Eng_sc->SetVoltB(comp, pos_min, aB*m_cos + aA*m_sin);
			}
		}
	}
}

void Engine_Ext_Periodic::WrapCurrents()
{
	// All three H components need the wrap H(max) = H(min) * exp(-j*phase):
	//   A(max) = A(min)*cos + B(min)*sin
	//   B(max) = B(min)*cos - A(min)*sin
	// The tangential components (Yee position: half a cell beyond the face) are the
	// ghosts used by the max-face E-updates in the normal-direction curl. The NORMAL
	// component has its nodes ON the face plane (integer normal index); the engine's
	// current loop stops one line early and never updates it, but the max-face E-updates
	// need it in the transverse curls -- so it must be wrapped as well. The min-face
	// H-updates (index 0) are all valid interior updates.
	unsigned int pos_min[3] = {0,0,0};
	unsigned int pos_max[3] = {0,0,0};
	pos_min[m_ny] = 0;
	pos_max[m_ny] = m_LineNr_max;

	const int comps[3] = {m_nyP, m_nyPP, m_ny};
	for (unsigned int i=0; i<m_numLines[0]; ++i)
	{
		pos_min[m_nyP] = i;
		pos_max[m_nyP] = i;
		for (unsigned int j=0; j<m_numLines[1]; ++j)
		{
			pos_min[m_nyPP] = j;
			pos_max[m_nyPP] = j;
			for (int c=0; c<3; ++c)
			{
				unsigned int comp = comps[c];
				FDTD_FLOAT cA = m_Eng_sc->Engine::GetCurr(comp, pos_min);
				FDTD_FLOAT cB = m_Eng_sc->GetCurrB(comp, pos_min);
				m_Eng_sc->Engine::SetCurr(comp, pos_max, cA*m_cos + cB*m_sin);
				m_Eng_sc->SetCurrB(comp, pos_max, cB*m_cos - cA*m_sin);
			}
		}
	}
}
