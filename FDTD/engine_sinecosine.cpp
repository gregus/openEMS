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

#include <utility>
#include "engine_sinecosine.h"

using std::cout;
using std::endl;

Engine_SineCosine* Engine_SineCosine::New(const Operator* op)
{
	cout << "Create FDTD engine (sine-cosine dual grid for periodic boundaries)" << endl;
	Engine_SineCosine* e = new Engine_SineCosine(op);
	e->Init();
	return e;
}

Engine_SineCosine::Engine_SineCosine(const Operator* op) : Engine(op)
{
	// keep m_type == BASIC (set by Engine base ctor) so existing extensions
	// dispatch to the base-class accessors and operate on grid A.
	volt_b_ptr = NULL;
	curr_b_ptr = NULL;
}

Engine_SineCosine::~Engine_SineCosine()
{
	Engine_SineCosine::Reset();
}

void Engine_SineCosine::Init()
{
	// allocates grid A (volt_ptr/curr_ptr) and initializes the extensions
	Engine::Init();
	// allocate the second grid B (sine field)
	volt_b_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("volt_b", numLines);
	curr_b_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("curr_b", numLines);
}

void Engine_SineCosine::Reset()
{
	delete volt_b_ptr;
	volt_b_ptr = NULL;
	delete curr_b_ptr;
	curr_b_ptr = NULL;
	Engine::Reset();
}

void Engine_SineCosine::UpdateVoltages(unsigned int startX, unsigned int numX)
{
	// grid A: read curr_A, write volt_A
	Engine::UpdateVoltages(startX, numX);
	// grid B: swap the active pointers, run the same kernel, then restore A as active
	std::swap(volt_ptr, volt_b_ptr);
	std::swap(curr_ptr, curr_b_ptr);
	Engine::UpdateVoltages(startX, numX);
	std::swap(volt_ptr, volt_b_ptr);
	std::swap(curr_ptr, curr_b_ptr);
}

void Engine_SineCosine::UpdateCurrents(unsigned int startX, unsigned int numX)
{
	// grid A: read volt_A, write curr_A
	Engine::UpdateCurrents(startX, numX);
	// grid B
	std::swap(volt_ptr, volt_b_ptr);
	std::swap(curr_ptr, curr_b_ptr);
	Engine::UpdateCurrents(startX, numX);
	std::swap(volt_ptr, volt_b_ptr);
	std::swap(curr_ptr, curr_b_ptr);
}
