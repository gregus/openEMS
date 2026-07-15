/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#ifndef ENGINE_EXT_MUR_ABC_H
#define ENGINE_EXT_MUR_ABC_H

#include "engine_extension.h"
#include "FDTD/engine.h"
#include "FDTD/engine_sinecosine.h"
#include "FDTD/operator.h"
#include "engine_extension_dispatcher.h"
#include "tools/arraylib/array_ij.h"

class Operator_Ext_Mur_ABC;

class Engine_Ext_Mur_ABC : public Engine_Extension
{
public:
	Engine_Ext_Mur_ABC(Operator_Ext_Mur_ABC* op_ext);
	virtual ~Engine_Ext_Mur_ABC();

	virtual void SetNumberOfThreads(int nrThread);

	virtual void SetEngine(Engine* eng);

	virtual void DoPreVoltageUpdates() {Engine_Ext_Mur_ABC::DoPreVoltageUpdates(0);}
	virtual void DoPreVoltageUpdates(int threadID);
	virtual void DoPostVoltageUpdates() {Engine_Ext_Mur_ABC::DoPostVoltageUpdates(0);}
	virtual void DoPostVoltageUpdates(int threadID);
	virtual void Apply2Voltages() {Engine_Ext_Mur_ABC::Apply2Voltages(0);}
	virtual void Apply2Voltages(int threadID);

protected:
	// The *Impl methods take the ABC state buffers as parameters so the same code
	// path can process grid A and, for the sine-cosine periodic engine, grid B
	// (see Engine_SineCosine::SwapGrids()).
	template <typename EngType>
	void DoPreVoltageUpdatesImpl(EngType* eng, int threadID,
	                             ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyP,
	                             ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyPP);

	template <typename EngType>
	void DoPostVoltageUpdatesImpl(EngType* eng, int threadID,
	                              ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyP,
	                              ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyPP);

	template <typename EngType>
	void Apply2VoltagesImpl(EngType* eng, int threadID,
	                        ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyP,
	                        ArrayLib::ArrayIJ<FDTD_FLOAT>& m_volt_nyPP);

	Operator_Ext_Mur_ABC* m_Op_mur;

	//! Non-NULL when the engine is the sine-cosine dual-grid engine; enables grid-B absorption.
	Engine_SineCosine* m_Eng_sc;

	inline bool IsActive() {if (m_Eng->GetNumberOfTimesteps()<m_start_TS) return false; return true;}
	unsigned int m_start_TS;

	// See detailed comments in operator_ext_mur_abc.h, not repeated here.
	int m_ny, m_nyP, m_nyPP;
	unsigned int m_LineNr;
	int m_LineNr_Shift;
	unsigned int m_numLines[2];

	std::vector<unsigned int> m_start;
	std::vector<unsigned int> m_numX;

	ArrayLib::ArrayIJ<FDTD_FLOAT>& m_Mur_Coeff_nyP;
	ArrayLib::ArrayIJ<FDTD_FLOAT>& m_Mur_Coeff_nyPP;
	ArrayLib::ArrayIJ<FDTD_FLOAT> m_volt_nyP; //n+1 direction
	ArrayLib::ArrayIJ<FDTD_FLOAT> m_volt_nyPP; //n+2 direction
	// second state buffers for the sine (grid B) field; only allocated for the sine-cosine engine
	ArrayLib::ArrayIJ<FDTD_FLOAT> m_volt_nyP_b;
	ArrayLib::ArrayIJ<FDTD_FLOAT> m_volt_nyPP_b;
};

#endif // ENGINE_EXT_MUR_ABC_H
