import Fourier.StaircaseTheorem
import Fourier.StaircaseCharges
import Fourier.CircuitSegment

/-!
# A single invocation with recursive calls left open

A boundary gives the state of the classical program and the ideal image
of every coherent input on the physical wires. Local operations must
work on that entire image. Recursive operations have specified endpoints
but no assumed error, gate count or running time. Their costs are filled
in by induction. The child list is chronological, including adjoints.
-/

noncomputable section
namespace Fourier.Staircase
open Young CliffordT

abbrev Logical (n : ℕ) := EuclideanSpace ℂ (Input n Unit)

structure Point (n q : ℕ) where
  pc : Machine.Config
  view : Logical n →ₗᵢ[ℂ] State q

/-- A request specifies a call, its entry and return points, and its
reserved number of wires (including the maximum of all child reserves). -/
abbrev Requests (n q : ℕ) := Call → Point n q → Point n q → ℕ → Prop

variable {n q p r g t w m u v : ℕ} {P : Machine.Program} {R : Rates}
    {a b z : Point n q} {e f : ℝ} {spec : Requests n q} {cs : List Call}

/-- The generated gates in chronological order and the operator error
on the incoming ideal image. -/
def Implements (P : Machine.Program) (a b : Point n q) (g t : ℕ) (e : ℝ) : Prop :=
  ∃ gs : Circuit q, gs.length = g ∧ Machine.Run P a.pc b.pc (gs.map Machine.token) t ∧
    ∀ x, dist (eval gs (a.view x)) (b.view x) ≤ e * ‖x‖

theorem Implements.id : Implements P a a 0 0 0 :=
  ⟨[],rfl,.nil _,by simp⟩

theorem Implements.join (ab : Implements P a b g t e) (bz : Implements P b z u v f) :
    Implements P a z (g+u) (t+v) (e+f) := by
  obtain ⟨xs,rfl,first,hx⟩ := ab
  obtain ⟨ys,rfl,last,hy⟩ := bz
  refine ⟨xs ++ ys,List.length_append,?_,?_⟩
  · rw [List.map_append]
    exact first.append last
  intro x
  rw [eval_append, add_mul]
  apply (dist_triangle _ (eval ys (b.view x)) _).trans
  rw [(eval ys).isometry.dist_eq]
  exact add_le_add (hx x) (hy x)

theorem Implements.ofSlot (job : Slot a.view b.view)
    (run : Machine.Run P a.pc b.pc (job.word.map Machine.token) t) (ok : job.error ≤ e) :
    Implements P a b job.word.length t e :=
  ⟨job.word,rfl,run,fun x => (job.clean x).trans (mul_le_mul_of_nonneg_right ok (norm_nonneg _))⟩

/-- Indices after the endpoints are child occurrences, local gates,
local generation time, local approximation slots, and child peak.
An exact piece can take zero slots even if it emits many gates. -/
inductive Body (P : Machine.Program) (spec : Requests n q) (p r : ℕ) :
    Point n q → Point n q → List Call → ℕ → ℕ → ℕ → ℕ → Prop where
  | done (a) : Body P spec p r a a [] 0 0 0 0
  | piece {a b z : Point n q} {cs : List Call} {g t m w k j : ℕ}
      (job : Slot a.view b.view)
      (run : Machine.Run P a.pc b.pc (job.word.map Machine.token) k)
      (ok : job.error ≤ (j : ℝ) * tol (localBits n p r))
      (tail : Body P spec p r b z cs g t m w) :
      Body P spec p r a z cs (job.word.length + g) (k+t) (j+m) w
  | invoke {a b z : Point n q} {c : Call} {cs : List Call} {g t m w s : ℕ}
      (request : spec c a b s)
      (tail : Body P spec p r b z cs g t m w) :
      Body P spec p r a z (c :: cs) g t m (max s w)

/-- A completed call. The two bills and the implementation concern
the same lengths, the same error, and the same supplied reserve. -/
def Realized (P : Machine.Program) (R : Rates) (p : ℕ) (c : Call)
    (a b : Point n q) (w : ℕ) : Prop :=
  ∃ g t e, Charges R n p [c] g t w e ∧ Implements P a b g t e

/-- Substitute solved child calls in place, without regrouping the
emitted gates. The accounting alone separates local and child costs. -/
theorem Body.resolve (body : Body P spec p r a z cs g t m w)
    (children : ∀ c ∈ cs, ∀ x y s, spec c x y s → Realized P R p c x y s) :
    ∃ gc tc ec, Charges R n p cs gc tc w ec ∧
      Implements P a z (g+gc) (t+tc) ((m : ℝ) * tol (localBits n p r) + ec) := by
  induction body with
  | done a =>
    refine ⟨0,0,0,.empty,?_⟩
    simpa using (Implements.id (P := P) (a := a))
  | @piece a b z cs g t m w k j job run ok _ ih =>
    obtain ⟨gc,tc,ec,charge,actual⟩ := ih children
    refine ⟨gc,tc,ec,charge,?_⟩
    rw [Nat.add_assoc,Nat.add_assoc,Nat.cast_add,add_mul,add_assoc]
    exact (Implements.ofSlot job run ok).join actual
  | @invoke a b z c cs g t m w s request _ ih =>
    obtain ⟨g₁,t₁,e₁,first,ab⟩ := children c List.mem_cons_self _ _ _ request
    obtain ⟨g₂,t₂,e₂,last,bz⟩ := ih (fun d hd => children d (List.mem_cons_of_mem _ hd))
    refine ⟨_,_,_,first.cons last,?_⟩
    rw [Nat.add_left_comm g, Nat.add_left_comm t, add_left_comm _ e₁]
    exact ab.join bz

end Fourier.Staircase
