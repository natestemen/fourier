import Fourier.StaircaseExchangeCollect

/-!
# The strict region, the middle turn and the weak region

The two extreme groups are fixed by the rule and never change
orientation. Both complete lists turn once between the regions.
Combining this with their collection turns gives three ranked
passes per chunk, even on the active subwords at a virtual cut.
-/

namespace Fourier.Staircase.Exchange
open Secondary

def change (d : Bool) (cs : List ℕ) := cs.reverse.map (fun i => Step.turn (d,i))
def pivot (cs : List ℕ) := change false cs ++ change true cs

theorem style_change (p : Profile) (d : Bool) {cs : List ℕ} (nd : cs.Nodup) (f : Rule) :
    Styled f p (change d cs) (changeSide p d cs) := by
  induction cs with
  | nil => rw [changed_nil]; exact .nil _
  | cons c cs ih =>
    obtain ⟨hc,nd⟩ := List.nodup_cons.mp nd
    rw [show change d (c::cs) = change d cs ++ [.turn (d,c)] by simp [change],← changed p d hc]
    exact (ih nd).append (.turn (.nil _))

theorem style_pivot (p : Profile) {cs : List ℕ} (nd : cs.Nodup) (f : Rule) :
    Styled f p (pivot cs) (both p cs) := by
  rw [pivot,← done p cs false]
  exact (style_change p false nd f).append (style_change _ true nd f)

theorem forget_pivot (cs : List ℕ) : forget (pivot cs) = [] := by
  simp [pivot,change,forget,List.filterMap_map]

def strictPart (bs : List Bin) (cs : List ℕ) :=
  loop (merge (groups false cs) (groups true cs) bs)
def weakPart (bs : List Bin) (cs : List ℕ) :=
  loop (ties (groups false cs) (groups true cs) bs) ++
    loop (back (merge (groups true cs) (groups false cs) bs))

def script (bs : List Bin) (j : ℕ) :=
  let cs := List.range j
  first false bs cs ++ strictPart bs cs ++ pivot cs ++ weakPart bs cs ++
    adjoint (first true bs cs)

theorem script_route (bs : List Bin) (j : ℕ) : forget (script bs j) = sweep bs j := by
  simp only [script,strictPart,weakPart,forget_append,forget_pivot,forget_loop,forget_adjoint,
    forget_first,List.nil_append,sweep,center,List.append_assoc]

variable {f : Rule} {bs : List Bin} (cs : List ℕ)

theorem start_sign (d : Bool) : Uniform start d cs d := fun _ _ => rfl
theorem second_sign (d : Bool) : Uniform (both start cs) d cs (!d) := by
  intro i hi
  simp [both,hi,start]

theorem strict_signs (reg : Regular f bs) :
    Styled f (both start cs) (strictPart bs cs) (both start cs) :=
  styled_jobs (merge_agrees reg ((second_sign cs false).ready reg) ((second_sign cs true).ready reg))

theorem weak_signs (reg : Regular f bs) : Styled f start (weakPart bs cs) start :=
  (styled_jobs (ties_agree ((start_sign cs false).ready reg)
    ((start_sign cs true).ready reg))).append
      (styled_jobs (flipped_agree (merge_agrees reg
        ((start_sign cs true).ready reg) ((start_sign cs false).ready reg))))

theorem script_style (j : ℕ) (reg : Regular f bs) :
    Styled f start (script bs j) (both start (List.range j)) := by
  let cs := List.range j
  have nd : cs.Nodup := List.nodup_range
  have a := first_style reg nd (start_sign cs false) (start_sign cs true)
  have b := style_pivot (both start cs) nd f
  have c := first_style reg nd (second_sign cs true) (second_sign cs false)
  rw [both_twice] at b c
  exact (((a.append (strict_signs cs reg)).append b).append (weak_signs cs reg)).append c.adjoint

theorem script_trace {s : ℕ} (cover : keys bs = List.range s) (j : ℕ) :
    Route (initial false s j) (forget (script bs j)) (initial true s j) := by
  rw [script_route]; exact sweep_route _ cover

end Fourier.Staircase.Exchange
