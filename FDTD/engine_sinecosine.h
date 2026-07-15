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

#ifndef ENGINE_SINECOSINE_H
#define ENGINE_SINECOSINE_H

#include <utility>
#include "engine.h"

//! Dual-grid real-valued engine implementing the sine-cosine method for Bloch-periodic boundaries.
/*!
  Two field states are carried: grid "A" (the cosine / real part) in the inherited
  volt_ptr/curr_ptr and grid "B" (the sine / imaginary part) in volt_b_ptr/curr_b_ptr.
  The interior Yee update runs on both grids every timestep (by reusing the base-class
  kernel via a pointer swap). The two grids are coupled only at the periodic side walls
  by the Engine_Ext_Periodic extension, which applies the real rotation equivalent to a
  complex Bloch phase multiply.

  The engine reports type BASIC so that all existing engine extensions (excitation, MUR,
  UPML, ...) operate transparently on grid A through the base-class accessors. Grid B is
  driven purely by the periodic wall coupling; at zero Bloch phase it stays identically
  zero and the method reduces to a plain periodic boundary on grid A.
*/
class Engine_SineCosine : public Engine
{
public:
	static Engine_SineCosine* New(const Operator* op);
	virtual ~Engine_SineCosine();

	virtual void Init();
	virtual void Reset();

	//! Interior voltage update; runs the base kernel on both grids A and B.
	virtual void UpdateVoltages(unsigned int startX, unsigned int numX);
	//! Interior current update; runs the base kernel on both grids A and B.
	virtual void UpdateCurrents(unsigned int startX, unsigned int numX);

	//! Swap the active (grid A) and sine (grid B) field buffers.
	/*! Lets a boundary extension (e.g. UPML) re-run its grid-A code path on grid B by
	    swapping the buffers, processing, and swapping back. Cheap pointer swap. */
	inline void SwapGrids()
	{
		std::swap(volt_ptr, volt_b_ptr);
		std::swap(curr_ptr, curr_b_ptr);
	}

	//! Access to the second (sine) voltage grid, used by the periodic coupling extension.
	inline FDTD_FLOAT GetVoltB(unsigned int n, const unsigned int pos[3]) const
	{
		ArrayLib::ArrayNIJK<FDTD_FLOAT>& volt = *volt_b_ptr;
		return volt(n, pos[0], pos[1], pos[2]);
	}
	inline void SetVoltB(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value)
	{
		ArrayLib::ArrayNIJK<FDTD_FLOAT>& volt = *volt_b_ptr;
		volt(n, pos[0], pos[1], pos[2]) = value;
	}
	inline FDTD_FLOAT GetCurrB(unsigned int n, const unsigned int pos[3]) const
	{
		ArrayLib::ArrayNIJK<FDTD_FLOAT>& curr = *curr_b_ptr;
		return curr(n, pos[0], pos[1], pos[2]);
	}
	inline void SetCurrB(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value)
	{
		ArrayLib::ArrayNIJK<FDTD_FLOAT>& curr = *curr_b_ptr;
		curr(n, pos[0], pos[1], pos[2]) = value;
	}

protected:
	Engine_SineCosine(const Operator* op);

	ArrayLib::ArrayNIJK<FDTD_FLOAT>* volt_b_ptr;
	ArrayLib::ArrayNIJK<FDTD_FLOAT>* curr_b_ptr;
};

#endif // ENGINE_SINECOSINE_H
