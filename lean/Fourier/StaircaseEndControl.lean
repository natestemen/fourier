import Fourier.StaircaseEndCost

/-!
# Common controls for endpoint calculations

The two expansion traversals, both strip samplers and the forward and
adjoint permutation sampler are independent of the exterior tag. Only
the deterministic blocks between these traversals require controls.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Joint
open CliffordT Cauchy.Control

variable {q r : ℕ} {α : Type}

structure Fixed (q : ℕ) where
  expandOld : Circuit q
  expandNew : Circuit q
  radix : Circuit q
  sampleOld : Circuit q
  sampleNew : Circuit q

structure Changes (q : ℕ) where
  beginOld : Circuit q
  splice : Circuit q
  unpack : Circuit q
  endOld : Circuit q
  beginNew : Circuit q
  endNew : Circuit q

def Changes.cost (A : Changes q) :=
  A.beginOld.length + A.splice.length + A.unpack.length + A.endOld.length +
    A.beginNew.length + A.endNew.length

def Changes.RunsOn (D : Changes (q+r)) (A : Changes q) (x : Bits r) :=
  Runs x D.beginOld A.beginOld ∧ Runs x D.splice A.splice ∧ Runs x D.unpack A.unpack ∧
  Runs x D.endOld A.endOld ∧ Runs x D.beginNew A.beginNew ∧ Runs x D.endNew A.endNew

namespace Fixed
variable (F : Fixed q) (A : Changes q)

def old := F.expandOld ++ A.beginOld ++ F.radix ++ A.splice ++ reverse F.radix ++
  A.unpack ++ F.sampleOld ++ A.endOld

def new := F.expandNew ++ A.beginNew ++ F.sampleNew ++ A.endNew

def cost := F.expandOld.length+F.expandNew.length+2*F.radix.length+
  F.sampleOld.length+F.sampleNew.length

def hold (r : ℕ) : Fixed (q+r) :=
  ⟨place (front _ _) F.expandOld,place (front _ _) F.expandNew,
    place (front _ _) F.radix,place (front _ _) F.sampleOld,place (front _ _) F.sampleNew⟩

theorem length : (F.old A).length + (F.new A).length = F.cost + A.cost := by
  simp only [old,new,List.length_append,reverse_length,cost,Changes.cost]
  omega

theorem hold_cost (r : ℕ) : (F.hold r).cost = F.cost := by
  simp only [hold,cost,place_length]

variable {A} {D : Changes (q+r)} {x : Bits r}

theorem old_runs (l : D.RunsOn A x) :
    Runs x ((F.hold r).old D) (F.old A) := by
  obtain ⟨start,middle,restore,finish,_,_⟩ := l
  exact (((((((place_run x F.expandOld).append start).append
    (place_run x F.radix)).append middle).append (place_run x F.radix).reverse).append
      restore).append (place_run x F.sampleOld)).append finish

theorem new_runs (l : D.RunsOn A x) :
    Runs x ((F.hold r).new D) (F.new A) := by
  obtain ⟨_,_,_,_,start,finish⟩ := l
  exact (((place_run x F.expandNew).append start).append (place_run x F.sampleNew)).append finish

theorem compile {s t : ℕ} (B : α → Changes q) (tag : α → Bits r)
    (E : Changes (q+r)) (runs : ∀ y, E.RunsOn (B y) (tag y))
    (paid : E.cost ≤ t) (single : ∀ y, (F.old (B y)).length+(F.new (B y)).length ≤ s) :
    ∃ U V : Circuit (q+r), (∀ y, Runs (tag y) U (F.old (B y))) ∧
      (∀ y, Runs (tag y) V (F.new (B y))) ∧ U.length+V.length ≤ s+t := by
  by_cases h : Nonempty α
  · obtain ⟨x⟩ := h
    refine ⟨(F.hold r).old E,(F.hold r).new E,fun y => F.old_runs (runs y),
      fun y => F.new_runs (runs y),?_⟩
    rw [length,hold_cost]
    have p := single x
    rw [length] at p
    exact Nat.add_le_add ((Nat.le_add_right _ _).trans p) paid
  · exact ⟨[],[],fun y => (h ⟨y⟩).elim,fun y => (h ⟨y⟩).elim,Nat.zero_le _⟩

end Fixed
end Fourier.Staircase.Profile.EdgeScan.Joint
