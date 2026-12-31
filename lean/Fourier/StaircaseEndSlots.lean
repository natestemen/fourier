import Fourier.StaircaseEndReserve

/-!
# Stretching the private cut by a permutation

All public coordinates beyond the active capacity see zeros. The same
permutation works on every cut with that vector of capacities. In
particular the permutation is independent of the pending bits and of
the actual contents of the strips.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Strip CliffordT Factor.Sensor

variable {b : ℕ} {g h : Geometry} {a : Frontier} {cs : List Cell}

def widen (a : Frontier) (le : g.capacity ≤ h.capacity) : Store.Address g a ↪ Store.Address h a where
  toFun i := ⟨i.1,i.2.castLE (le _)⟩
  inj' := by
    rintro ⟨i,j⟩ ⟨l,r⟩ he
    have eq := congrArg Sigma.fst he
    change i = l at eq
    subst l
    have f := congrArg (fun z : Store.Address h a => z.2.val) he
    exact congrArg (Sigma.mk i) (Fin.ext f)

def labels (g : Geometry) (a : Frontier) : Store.Address g a ≃ Fin (Store.count g a) :=
  finSigmaFinEquiv

def ports (le : g.capacity ≤ h.capacity) (room : Store.count h a ≤ 2*b) :
    Fin (Store.count g a) ↪ Fin (2*b) where
  toFun j := ((labels h a) (widen a le ((labels g a).symm j))).castLE room
  inj' _ _ eq := (labels g a).symm.injective ((widen a le).injective
    ((labels h a).injective (Fin.ext (congrArg (Fin.val (n := 2*b)) eq))))

variable (le : g.capacity ≤ h.capacity) (small : Store.count g a ≤ 2*b)
    (room : Store.count h a ≤ 2*b)

theorem ports_at (i : Fin a.length) (j : Fin (g.capacity (a.get i))) :
    ports le room (labels g a ⟨i,j⟩) = slot room i (j.castLE (le _)) := by
  rw [ports,Function.Embedding.coeFn_mk,Equiv.symm_apply_apply]
  rfl

def payload (h : Geometry) (x : g.Cut a cs) (i : Fin (2*b)) : Cell :=
  if f : i.val < Store.count h a then boxes h x ⟨_,f⟩ else (0,0)

theorem payload_at (x : g.Cut a cs) (i : Fin a.length) (j : Fin (h.capacity (a.get i))) :
    payload h x (slot room i j) = Store.position (Store.change x i.val) j.val := by
  have ok : (slot room i j).val < Store.count h a := (labels h a ⟨i,j⟩).isLt
  rw [payload,dif_pos ok]
  change boxes h x (labels h a ⟨i,j⟩) = _
  unfold boxes labels
  erw [Equiv.symm_apply_apply]

theorem payload_port (x : g.Cut a cs) (p : Fin (Store.count g a)) :
    payload h x (ports le room p) = boxes g x p := by
  obtain ⟨⟨i,j⟩,rfl⟩ := (labels g a).surjective p
  rw [ports_at,payload_at]
  unfold boxes labels
  erw [Equiv.symm_apply_apply]
  rfl

theorem payload_off (x : g.Cut a cs) (j : Fin (2*b)) (miss : j ∉ Set.range (ports le room)) :
    payload h x j = (0,0) := by
  by_cases ok : j.val < Store.count h a
  · obtain ⟨⟨i,r⟩,eq⟩ := (labels h a).surjective ⟨j.val,ok⟩
    have e : slot room i r = j := Fin.ext (congrArg (Fin.val (n := Store.count h a)) eq)
    rw [← e,payload_at,Store.position,dif_neg]
    intro lt
    let u : Fin (g.capacity (a.get i)) := ⟨r.val,lt.trans_le (Store.change_cap x i)⟩
    apply miss
    exact ⟨labels g a ⟨i,u⟩,(ports_at le room i u).trans e⟩
  · rw [payload,dif_neg ok]

include le small room in
theorem reorder :
    ∃ π : Equiv.Perm (Fin (2*b)), ∀ (x : g.Cut a cs) (j : Fin (2*b)),
      payload g x (π j) = payload h x j := by
  obtain ⟨_,π,_,_,on⟩ := Wire.move (ports (g := g) le_rfl small) (ports le room)
  refine ⟨π,fun x j => ?_⟩
  by_cases test : j ∈ Set.range (ports le room)
  · obtain ⟨p,rfl⟩ := test
    rw [on,payload_port,payload_port]
  · have away : π j ∉ Set.range (ports (g := g) le_rfl small) := by
      rintro ⟨p,e⟩
      exact test ⟨p,π.injective ((on p).trans e)⟩
    rw [payload_off _ _ _ _ away,payload_off _ _ _ _ test]

end Fourier.Staircase.Profile.EdgeScan.Reserve
