import Fourier.SingletonFrontier

/-!
# Exterior paths with arbitrary public cell order

The public rectangle uses a particular chronological order. The proof for
an exterior walk needs only an adjacent pair on a nonrepeating frontier
and a fresh unprocessed cell. We construct the genuine split also for
those walks and treat a reordering of the matching table as a relabeling
of wires.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Edge Strip

variable {g : Geometry} {a b d : Frontier} {cs ds es : List Cell} {c : Cell}
    {n k : ℕ} {s : Orientation} {D : BandKernel}

namespace BandKernel

theorem arbitrary_entry (sw : SwapAt c a b k)
    (opp : g.sign (row c.1) = DiagramWindow.dualSign (g.sign (col c.2)))
    (fresh : c ∉ cs) (hk : k+1 = vertex n c)
    (x : g.Cut a (c::cs)) (y : g.Cut b cs) :
    (swap sw opp fresh).layer (Pi.single x 1) y = kernel n [c] (ds := cs) x y := by
  obtain ⟨⟨z,P⟩,rfl⟩ := (swap sw opp fresh).incoming.surjective x
  rw [Split.layer_single,Finset.sum_apply]
  refine Eq.trans ?_ (kernel_step (cs := []) opp sw fresh z P y hk (by simp))
  apply Finset.sum_congr rfl
  intro Q _
  rw [Pi.smul_apply,smul_eq_mul]
  have eq (x : g.Cut b cs) :
      (Pi.single x 1 : g.Cut b cs → ℂ) y = kernel n [] (ds := cs) x y := by
    simp [Pi.single_apply,kernel,Unchanged.nil]
  exact congrArg (_ * ·) (eq (after sw opp fresh z Q))

theorem arbitrary_commute (sw : SwapAt c a b k)
    (opp : g.sign (row c.1) = DiagramWindow.dualSign (g.sign (col c.2)))
    (fresh : c ∉ cs) (hk : k+1 = vertex n c) (far : D.Away c (k+1))
    (v : g.Cut a (c::cs) → ℂ) :
    (swap sw opp fresh).layer (D.act v) = D.act ((swap sw opp fresh).layer v) := by
  let L := (swap sw opp fresh).layer
  have at_entry (f : g.Cut a (c::cs) → ℂ) (y : g.Cut b cs) :
      L f y = ∑ x, kernel n [c] (ds := cs) x y * f x := by
    have e : ∑ x, f x • (Pi.single x 1 : g.Cut a (c::cs) → ℂ) = f := by
      ext i
      simp [Finset.sum_apply,Pi.single_apply]
    conv_lhs => rw [← e,map_sum,Finset.sum_apply]
    simp only [L,map_smul,Pi.smul_apply,smul_eq_mul,arbitrary_entry sw opp fresh hk,mul_comm]
    rfl
  funext y
  change L (D.act v) y = ∑ w : g.Cut b cs, D.coeff y w * L v w
  simp only [at_entry,act,Finset.mul_sum,← mul_assoc]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  rw [← Finset.sum_mul,← Finset.sum_mul]
  exact congrArg (· * v x) (diamond sw opp fresh far hk x y)

/-- A change of the exterior frontier by actual local matrices. -/
structure Transport (D : BandKernel) (g : Geometry) (a : Frontier) (cs : List Cell)
    (b : Frontier) (ds : List Cell) where
  map : (g.Cut a cs → ℂ) ≃ₗ[ℂ] (g.Cut b ds → ℂ)
  unitary : ∀ v w, (∑ y, conj (map v y) * map w y) = ∑ x, conj (v x) * w x
  commutes : ∀ v, map (D.act v) = D.act (map v)

namespace Transport

def refl (D : BandKernel) (g : Geometry) (a : Frontier) (cs : List Cell) :
    D.Transport g a cs a cs :=
  ⟨LinearEquiv.refl _ _,fun _ _ => rfl,fun _ => rfl⟩

def trans (V : D.Transport g a cs b ds) (W : D.Transport g b ds d es) :
    D.Transport g a cs d es where
  map := V.map.trans W.map
  unitary v w := (W.unitary _ _).trans (V.unitary v w)
  commutes v := (congrArg W.map (V.commutes v)).trans (W.commutes _)

def symm (V : D.Transport g a cs b ds) : D.Transport g b ds a cs where
  map := V.map.symm
  unitary v w := by
    simpa only [LinearEquiv.apply_symm_apply] using
      (V.unitary (V.map.symm v) (V.map.symm w)).symm
  commutes v := by
    apply V.map.injective
    rw [V.commutes,LinearEquiv.apply_symm_apply,LinearEquiv.apply_symm_apply]

def single (sw : SwapAt c a b k)
    (opp : g.sign (row c.1) = DiagramWindow.dualSign (g.sign (col c.2)))
    (fresh : c ∉ cs) (hk : k+1 = vertex n c) (far : D.Away c (vertex n c)) :
    D.Transport g a (c::cs) b cs where
  map := {
    toLinearMap := (swap sw opp fresh).layer
    invFun := (swap sw opp fresh).back
    left_inv := (swap sw opp fresh).left_inverse
    right_inv := (swap sw opp fresh).right_inverse }
  unitary v w := by
    letI := spectatorFintype sw g cs
    letI : Fintype (swap sw opp fresh).Sector := by
      change Fintype (g.ActiveSector a c cs k)
      infer_instance
    exact (swap sw opp fresh).isometry v w
  commutes := arbitrary_commute sw opp fresh hk (hk.symm ▸ far)

theorem location (adj : Adjacent n c a b) (nd : a.Nodup) :
    SwapAt c a b (vertex n c - 1) := by
  obtain ⟨pos,lt,h₁,h₂,h₃,h₄⟩ := adj.positions
  have eq : vertex n c - 1 + 1 = vertex n c := by omega
  exact ⟨by omega,adj.perm.length_eq,h₁,by rw [eq];exact h₂,h₃,by rw [eq];exact h₄,
    fun i hi hi' => adj.spectator (by omega) (by omega),nd⟩

/-- A route with a typed list of intermediate frontiers. The current
matching cell must be fresh. There is no column-major restriction. -/
inductive Walk (n : ℕ) (ds : List Cell) :
    Frontier → List Cell → Frontier → Type
  | nil (a) : Walk n ds a [] a
  | cons {a b d c cs} (sw : SwapAt c a b (vertex n c - 1))
      (pos : 0 < vertex n c) (fresh : c ∉ cs ++ ds)
      (tail : Walk n ds b cs d) : Walk n ds a (c::cs) d

theorem walk (route : Route n a cs b) (nd : a.Nodup)
    (fresh : (cs ++ ds).Nodup) :
    Nonempty (Walk n ds a cs b) := by
  induction route with
  | nil => exact ⟨.nil _⟩
  | @cons a b d c cs adj rest ih =>
    obtain ⟨hd,tl⟩ := List.nodup_cons.mp fresh
    obtain ⟨W⟩ := ih (adj.perm.nodup_iff.mp nd) tl
    exact ⟨.cons (location adj nd) adj.positions.1 hd W⟩

def oneMap (s : Orientation) (sw : SwapAt c a b k) (fresh : c ∉ cs) :
    ((grid s).Cut a (c::cs) → ℂ) ≃ₗ[ℂ] ((grid s).Cut b cs → ℂ) where
  toLinearMap := (swap (g := grid s) sw rfl fresh).layer
  invFun := (swap (g := grid s) sw rfl fresh).back
  left_inv := (swap (g := grid s) sw rfl fresh).left_inverse
  right_inv := (swap (g := grid s) sw rfl fresh).right_inverse

def walkMap (s : Orientation) : {a b : Frontier} → {cs : List Cell} → Walk n ds a cs b →
    ((grid s).Cut a (cs ++ ds) → ℂ) ≃ₗ[ℂ] ((grid s).Cut b ds → ℂ)
  | _,_,_,.nil _ => LinearEquiv.refl _ _
  | _,_,_,.cons sw _ hd tail => (oneMap s sw hd).trans (walkMap s tail)

def along (s : Orientation) : {a b : Frontier} → {cs : List Cell} → Walk n ds a cs b →
    (∀ c ∈ cs, D.Away c (vertex n c)) → D.Transport (grid s) a (cs ++ ds) b ds
  | _,_,_,.nil _,_ => refl _ _ _ _
  | _,_,_,.cons sw pos hd tail,far =>
    (single (g := grid s) sw rfl hd (Nat.sub_add_cancel pos) (far _ List.mem_cons_self)).trans
      (along s tail (fun _ h => far _ (List.mem_cons_of_mem _ h)))

theorem along_eq (s : Orientation) (W : Walk n ds a cs b)
    (far : ∀ c ∈ cs, D.Away c (vertex n c)) :
    (along s W far).map = walkMap s W := by
  induction W with
  | nil => rfl
  | cons sw pos hd tail ih =>
    rw [along,walkMap,trans]
    simp only [ih]
    rfl

def reorderBits (e : cs.Perm ds) (T : BitTable cs) : BitTable ds :=
  fun u => T ⟨u.val,e.mem_iff.mpr u.property⟩

theorem reorder_pending (e : cs.Perm ds) (T : BitTable cs) (axis : Cell → ℕ) (i : ℕ) :
    pending axis i (reorderBits e T) = pending axis i T := by
  unfold pending
  apply Finset.sum_congr (show ds.toFinset = cs.toFinset from Finset.ext fun _ => by simpa using e.mem_iff.symm)
  intro c hc
  have h := List.mem_toFinset.mp hc
  rw [dif_pos h,dif_pos (e.mem_iff.mp h)]
  rfl

def orderCut (g : Geometry) (a : Frontier) (e : cs.Perm ds) (x : g.Cut a cs) : g.Cut a ds where
  bits := reorderBits e x.bits
  shape := x.shape
  start := x.start
  finish := x.finish
  link i u h := by
    have l := x.link i u h
    cases u <;> simp only [Link,hits,reorder_pending] <;> exact l

def orderEquiv (g : Geometry) (a : Frontier) (e : cs.Perm ds) : g.Cut a cs ≃ g.Cut a ds where
  toFun := orderCut g a e
  invFun := orderCut g a e.symm
  left_inv _ := Cut.ext rfl rfl
  right_inv _ := Cut.ext rfl rfl

theorem order_booked (e : cs.Perm ds) (T : BitTable cs) (c : Cell) :
    booked (reorderBits e T) c = booked T c := by
  by_cases h : c ∈ cs
  · rw [booked,booked,dif_pos h,dif_pos (e.mem_iff.mp h)]
    rfl
  · rw [booked,booked,dif_neg h,dif_neg (mt e.mem_iff.mpr h)]

theorem order_entry (e : cs.Perm ds) (x y : g.Cut a cs) :
    D.coeff (orderEquiv g a e y) (orderEquiv g a e x) = D.coeff y x := by
  have h : D.Agree (orderEquiv g a e x) (orderEquiv g a e y) ↔ D.Agree x y := by
    have bits : D.Mark (reorderBits e x.bits) (reorderBits e y.bits) ↔ D.Mark x.bits y.bits := by
      simp only [Mark,order_booked]
    exact ⟨fun d => ⟨bits.mp d.marks,d.shape⟩,fun d => ⟨bits.mpr d.marks,d.shape⟩⟩
  rw [coeff,coeff,if_congr h rfl rfl]
  rfl

def reorder (D : BandKernel) (g : Geometry) (a : Frontier) (e : cs.Perm ds) :
    D.Transport g a cs a ds where
  map := renameSpace (orderEquiv g a e)
  unitary v w := by
    rw [← Equiv.sum_comp (orderEquiv g a e)]
    simp [renameSpace_apply]
  commutes v := by
    funext y
    obtain ⟨x,rfl⟩ := (orderEquiv g a e).surjective y
    rw [renameSpace_apply,Equiv.symm_apply_apply,act,act,← Equiv.sum_comp (orderEquiv g a e)]
    simp only [renameSpace_apply,Equiv.symm_apply_apply,order_entry]

end Transport
end BandKernel
end Fourier.RectangleSchedule.UnitGrid
