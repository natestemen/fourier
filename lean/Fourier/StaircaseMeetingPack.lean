import Fourier.StaircaseMeetingCharges

/-!
# Repacking the signed fields into the actual hand-off wires

The field layout is independent of the occupied shape. Repacking
uses fixed indices and costs one Boolean batch, even for a strip
shorter than the public number of shape drops.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Rebuild
open CliffordT RectangleSchedule.UnitGrid.Chunks
open Exchange.OpenRun Exchange.OpenRun.Padding.Active
open Young.StripSeed Strip Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move

variable {α : Type} {m k l n h u : ℕ} {a : FiniteExterior.Plan}

def packed (w : ℕ) (v : Fin k → ℕ) := pack w v
def neg (d x : ℕ) := (2^d-x%2^d)%2^d

def ledger (a : FiniteExterior.Plan) (E : Edges a) (r : ℕ) :=
  Fin.append (packed a.d (fun _ : Fin 1 => r))
    (Fin.append (packed a.d (fun _ : Fin 1 => neg a.d r))
      (Fin.append (packed a.d (fun i => (E i).lo))
        (Fin.append (packed a.d (fun i => (E i).hi))
          (Fin.append (packed a.d (fun i => (E i).width))
            (packed a.d (fun i => neg a.d (E i).width))))))

theorem located (i : Fin (length a h)) :
    ∃ v : Fragment a h, locate a h v = wire a h i := by
  have e : wire a h i ∈ support a h := ((support a h).orderIsoOfFin rfl i).property
  obtain ⟨v,_,f⟩ := Finset.mem_image.mp e
  exact ⟨v,f⟩

theorem header (C : Finset Contents.Cell) (s : Orientation) (r : Bool) (d : Fin a.d) :
    raw a h m s C (locate a h (r,.inl d)) = Digit.binary a.d (DeltaRead.increment a r C.card) d := by
  have e := DeltaRead.phase_at (a := a) (h := h) (b := m) (s := s)
    r (d.castAdd (((patch a).K-1)*(2*(patch a).d))) C
  exact e.trans (Fin.append_left _ _ d)

theorem entry (C : Finset Contents.Cell) (s : Orientation) (r low : Bool)
    (i : Fin (min h a.K)) (w : Bool) (d : Fin a.d) :
    raw a h m s C (locate a h (r,.inr (low,i,w,d))) =
      Digit.binary a.d (number (edge a r
        (intervals a m s C (i.castLE (min_le_right _ _))) low) w) d := by
  let j := i.castLE (min_le_right h a.K)
  let t := Cauchy.Cuts.Runs.fields (patch a) (Cauchy.Cuts.index a (low,j),w,d)
  have e := DeltaRead.phase_at (a := a) (h := h) (b := m) (s := s) r (Fin.natAdd (patch a).d t) C
  have lt : j.val < h := lt_of_lt_of_le i.isLt (min_le_left _ _)
  simp only [phase,t,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply,
    changes,clipped,if_pos lt] at e
  exact e

theorem routes (m h : ℕ) (s : Orientation) (C : α → Finset Contents.Cell)
    (fit : ∀ z i, (intervals a m s (C z) i).width < 2^a.d) :
    Wires (fun z => ledger a (intervals a m s (C z)) (C z).card)
      (fun z => packet a h m s (C z)) := by
  intro j
  obtain ⟨⟨r,u⟩,e⟩ := located j
  left
  cases u with
  | inl d =>
    let i := finProdFinEquiv ((0 : Fin 1),d)
    cases r with
    | false =>
      refine ⟨i.castAdd _,fun z => ?_⟩
      simp only [packet,Function.comp_apply,← e,header,ledger,Fin.append_left,packed,Padding.Active.pack,i,Binary.field_at]
      rfl
    | true =>
      refine ⟨Fin.natAdd _ (i.castAdd _),fun z => ?_⟩
      simp only [packet,Function.comp_apply,← e,header,ledger,Fin.append_right,Fin.append_left,
        packed,Padding.Active.pack,i,Binary.field_at]
      rfl
  | inr p =>
    obtain ⟨low,i,w,d⟩ := p
    let t := finProdFinEquiv (i.castLE (min_le_right h a.K),d)
    cases w with
    | false =>
      cases low
      · refine ⟨Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ (t.castAdd _))),fun z => ?_⟩
        simp only [packet,Function.comp_apply,← e,entry,ledger,Fin.append_right,Fin.append_left,
          packed,Padding.Active.pack,t,Binary.field_at]
        rfl
      · refine ⟨Fin.natAdd _ (Fin.natAdd _ (t.castAdd _)),fun z => ?_⟩
        simp only [packet,Function.comp_apply,← e,entry,ledger,Fin.append_right,Fin.append_left,
          packed,Padding.Active.pack,t,Binary.field_at]
        rfl
    | true =>
      by_cases eq : low = r
      · refine ⟨Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ (t.castAdd _)))),fun z => ?_⟩
        simp only [packet,Function.comp_apply,← e,entry,ledger,Fin.append_right,Fin.append_left,
          packed,Padding.Active.pack,t,Binary.field_at,number,edge,if_pos eq,↓reduceIte,Nat.mod_eq_of_lt (fit z _)]
      · refine ⟨Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ (Fin.natAdd _ t)))),fun z => ?_⟩
        simp only [packet,Function.comp_apply,← e,entry,ledger,Fin.append_right,packed,Padding.Active.pack,t,
          Binary.field_at,number,edge,if_neg eq,↓reduceIte,neg]

theorem rebuild (B : Setup m a u) (room : Nat.sqrt (2*m) ≤ a.K)
    {x : α → Bits n} (nz : 0 < n) {R S : α → YoungDiagram}
    (cap : ∀ z, (R z).card ≤ m) (data : Reads x (fun z => shape m (R z)))
    (fit : ∀ z, (S z).card ≤ m) (data' : Reads x (fun z => shape m (S z)))
    (s : Orientation) (v : ∀ z, Valid s (R z) (S z)) (h : ℕ) :
    CanWrite u 3107 x (fun z => packet a h m s ((S z).cells \ (R z).cells)) := by
  let X := B.input x nz
  have H : Room X m := B.room x nz
  have short : a.K ≤ X.cap := B.bound.trans (Nat.mul_le_mul_right _ (by decide : 3 ≤ 6))
  have size := amount H B.data B.normal short cap data fit data' s v
  obtain ⟨lo,hi,w⟩ := fields H room short cap data fit data' s v
  have F : ∀ z i, (lines m a R S s z i).width < 2^a.d := w.choose.fit
  have joint := size.send.append (size.neg.send.append (lo.send.append
    (hi.send.append (w.send.append w.neg.send))))
  have pos : 0 < 1*a.d+(1*a.d+(a.K*a.d+(a.K*a.d+(a.K*a.d+a.K*a.d)))) :=
    Nat.add_pos_left (Nat.mul_pos (Nat.succ_pos _) B.depth) _
  exact joint.follow (CanWrite.wires B.library pos
    (routes (a := a) m h s (fun z => (S z).cells \ (R z).cells) F))

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Rebuild
